//! Per-tenant gateway limits named by the enterprise quota hook.
//!
//! Every tenant is held to the gateway's `IZWI_GATEWAY_TENANT_*` defaults
//! unless `QuotaLimiter::tenant_limits` names other limits for it. The
//! answers are cached per tenant key for `IZWI_GATEWAY_TENANT_LIMITS_TTL_SECS`
//! (30 s by default), so a request looks its tenant up in a map and the hook
//! is asked at most once per tenant per TTL:
//!
//! - a tenant seen for the first time waits for the hook (2 s at most);
//!   concurrent requests of that tenant wait for the same call;
//! - an expired answer keeps serving while one background call refreshes it;
//! - when a call fails or runs out of time the gateway keeps the answer it
//!   had, or uses its defaults when it had none, and asks again after a few
//!   seconds. Both are logged and counted, with no tenant label.
//!
//! An override is clamped to the gateway's hard caps (concurrency also to
//! its maximum owned work) and divided by the fleet partition, exactly as
//! the defaults are at boot. The cache holds at most as many tenants as the
//! rate limiter tracks.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use izwi_hooks::{Principal, QuotaLimiter, TenantLimits, TenantLimitsRequest, TenantScope};
use tokio::sync::OnceCell;
use tracing::warn;

use crate::gateway_fleet::FleetPartition;
use crate::gateway_rate_quota::{
    RateLimits, DEFAULT_GATEWAY_MAX_TRACKED_TENANTS, MAX_GATEWAY_TENANT_BURST_REQUESTS,
    MAX_GATEWAY_TENANT_REQUESTS_PER_MINUTE, MAX_GATEWAY_TENANT_TOKENS_PER_MINUTE,
};
use crate::gateway_tenant_concurrency::MAX_TENANT_CONCURRENT_WORK;

const TTL_ENV: &str = "IZWI_GATEWAY_TENANT_LIMITS_TTL_SECS";
/// How long a tenant's limits are kept before the hook is asked again.
pub const DEFAULT_GATEWAY_TENANT_LIMITS_TTL: Duration = Duration::from_secs(30);
const MAX_TTL_SECS: u64 = 3_600;
/// How long one `tenant_limits` call may take.
pub const MAX_GATEWAY_TENANT_LIMITS_HOOK_TIME: Duration = Duration::from_secs(2);
/// How soon a tenant whose lookup failed is asked again.
const FAILED_LOOKUP_RETRY: Duration = Duration::from_secs(5);
const FALLBACKS_METRIC: &str = "izwi_gateway_tenant_limits_fallbacks_total";

/// The limits one request is held to: its tenant's override where the
/// quota hook named one, the gateway's defaults otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EffectiveLimits {
    pub rate: RateLimits,
    pub max_concurrent: usize,
}

/// One tenant's override, already clamped and divided by the fleet
/// partition. `None` keeps the default; `tokens_per_minute: Some(None)`
/// turns the token limit off.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TenantOverride {
    requests_per_minute: Option<u32>,
    burst_requests: Option<u32>,
    tokens_per_minute: Option<Option<u32>>,
    max_concurrent: Option<usize>,
}

impl TenantOverride {
    fn from_hook(limits: &TenantLimits, partition: Option<FleetPartition>) -> Self {
        let share =
            |total: u32| partition.map_or(total, |partition| partition.partition_limit(total));
        let concurrency_share = |total: u32| {
            partition.map_or(total, |partition| partition.partition_concurrency(total))
        };
        Self {
            requests_per_minute: limits
                .requests_per_minute
                .map(|value| share(value.clamp(1, MAX_GATEWAY_TENANT_REQUESTS_PER_MINUTE))),
            burst_requests: limits
                .burst_requests
                .map(|value| share(value.clamp(1, MAX_GATEWAY_TENANT_BURST_REQUESTS))),
            tokens_per_minute: limits.tokens_per_minute.map(|value| {
                (value > 0).then(|| share(value.min(MAX_GATEWAY_TENANT_TOKENS_PER_MINUTE)))
            }),
            max_concurrent: limits.max_concurrent.map(|value| {
                let cap = u32::try_from(MAX_TENANT_CONCURRENT_WORK).unwrap_or(u32::MAX);
                usize::try_from(concurrency_share(value.clamp(1, cap))).unwrap_or(1)
            }),
        }
    }

    /// `defaults` with this override's limits in place; concurrency is held
    /// to the gateway's `max_owned_work`.
    pub fn apply(self, defaults: EffectiveLimits, max_owned_work: usize) -> EffectiveLimits {
        EffectiveLimits {
            rate: RateLimits {
                requests_per_minute: self
                    .requests_per_minute
                    .unwrap_or(defaults.rate.requests_per_minute),
                burst_requests: self.burst_requests.unwrap_or(defaults.rate.burst_requests),
                tokens_per_minute: self
                    .tokens_per_minute
                    .unwrap_or(defaults.rate.tokens_per_minute),
            },
            max_concurrent: self
                .max_concurrent
                .map_or(defaults.max_concurrent, |value| {
                    value.min(max_owned_work).max(1)
                }),
        }
    }
}

/// How long a tenant's limits are kept, the fleet partition overrides are
/// divided by, and how many tenants are cached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatewayTenantLimitsConfig {
    ttl: Duration,
    partition: Option<FleetPartition>,
    capacity: usize,
    hook_time: Duration,
}

impl Default for GatewayTenantLimitsConfig {
    fn default() -> Self {
        Self {
            ttl: DEFAULT_GATEWAY_TENANT_LIMITS_TTL,
            partition: None,
            capacity: DEFAULT_GATEWAY_MAX_TRACKED_TENANTS,
            hook_time: MAX_GATEWAY_TENANT_LIMITS_HOOK_TIME,
        }
    }
}

impl GatewayTenantLimitsConfig {
    /// Reads `IZWI_GATEWAY_TENANT_LIMITS_TTL_SECS` (1 to 3600, default 30).
    pub fn from_env() -> Result<Self, String> {
        let ttl = match std::env::var(TTL_ENV) {
            Ok(value) => value
                .trim()
                .parse::<u64>()
                .ok()
                .filter(|secs| (1..=MAX_TTL_SECS).contains(secs))
                .map(Duration::from_secs)
                .ok_or_else(|| format!("{TTL_ENV} must be 1..={MAX_TTL_SECS}"))?,
            Err(std::env::VarError::NotPresent) => DEFAULT_GATEWAY_TENANT_LIMITS_TTL,
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err(format!("{TTL_ENV} must be 1..={MAX_TTL_SECS}"))
            }
        };
        Ok(Self {
            ttl,
            ..Self::default()
        })
    }

    /// Overrides are fleet totals: each gateway of `partition` takes its
    /// share.
    pub fn with_partition(mut self, partition: Option<FleetPartition>) -> Self {
        self.partition = partition;
        self
    }

    /// Cache at most `capacity` tenants (the rate limiter's tracked
    /// tenants).
    pub fn with_capacity(mut self, capacity: usize) -> Self {
        self.capacity = capacity.max(1);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = ttl;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_hook_time(mut self, hook_time: Duration) -> Self {
        self.hook_time = hook_time;
        self
    }
}

/// What a lookup found, and for how long it holds.
#[derive(Clone, Copy)]
struct Lookup {
    limits: Option<TenantOverride>,
    fresh_for: Duration,
}

enum Slot {
    Ready {
        limits: Option<TenantOverride>,
        expires_at: Instant,
        refreshing: bool,
    },
    /// The tenant's first lookup, which every request of it waits for.
    Loading(Arc<OnceCell<Lookup>>),
}

/// The per-tenant limits cache in front of `QuotaLimiter::tenant_limits`.
#[derive(Clone)]
pub struct GatewayTenantLimits {
    inner: Arc<Inner>,
}

struct Inner {
    config: GatewayTenantLimitsConfig,
    slots: Mutex<HashMap<[u8; 32], Slot>>,
    fallbacks: AtomicU64,
}

impl Default for GatewayTenantLimits {
    fn default() -> Self {
        Self::new(GatewayTenantLimitsConfig::default())
    }
}

impl std::fmt::Debug for GatewayTenantLimits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GatewayTenantLimits")
            .field("ttl", &self.inner.config.ttl)
            .field("cached", &self.lock().len())
            .finish_non_exhaustive()
    }
}

/// One background refresh. Dropping it settles the tenant's slot, so a
/// refresh that panics or is cancelled counts as a failed one instead of
/// leaving the slot marked as refreshing for good.
struct Refresh {
    cache: GatewayTenantLimits,
    tenant_key: [u8; 32],
    /// The hook's answer, once it gave one.
    answer: Option<Option<TenantOverride>>,
}

impl Refresh {
    /// The hook answered (`None`: it failed or ran out of time).
    fn answered(&mut self, answer: Option<Option<TenantOverride>>) {
        self.answer = answer;
    }
}

impl Drop for Refresh {
    fn drop(&mut self) {
        let ttl = self.cache.inner.config.ttl;
        let mut slots = self.cache.lock();
        if let Some(Slot::Ready {
            limits,
            expires_at,
            refreshing,
        }) = slots.get_mut(&self.tenant_key)
        {
            match self.answer {
                Some(answer) => {
                    *limits = answer;
                    *expires_at = Instant::now() + ttl;
                }
                None => *expires_at = Instant::now() + ttl.min(FAILED_LOOKUP_RETRY),
            }
            *refreshing = false;
        }
    }
}

/// What a request found in the cache.
enum Found {
    Limits(Option<TenantOverride>),
    Stale(Option<TenantOverride>),
    Wait(Arc<OnceCell<Lookup>>),
}

impl GatewayTenantLimits {
    pub fn new(config: GatewayTenantLimitsConfig) -> Self {
        Self {
            inner: Arc::new(Inner {
                config,
                slots: Mutex::new(HashMap::new()),
                fallbacks: AtomicU64::new(0),
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<[u8; 32], Slot>> {
        self.inner
            .slots
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Lookups that fell back to a kept answer or to the defaults because
    /// the hook failed or ran out of time.
    pub fn fallbacks(&self) -> u64 {
        self.inner.fallbacks.load(Ordering::Relaxed)
    }

    /// The override `quotas` names for the tenant `tenant_key`, `None` for
    /// the gateway's defaults. `principal` is the caller asking; the answer
    /// is kept for every principal of the tenant.
    pub async fn resolve(
        &self,
        quotas: &Arc<dyn QuotaLimiter>,
        principal: &Principal,
        tenant_key: [u8; 32],
    ) -> Option<TenantOverride> {
        let found = {
            let now = Instant::now();
            let mut slots = self.lock();
            match slots.get_mut(&tenant_key) {
                Some(Slot::Ready {
                    limits,
                    expires_at,
                    refreshing,
                }) => {
                    if now < *expires_at || *refreshing {
                        Found::Limits(*limits)
                    } else {
                        *refreshing = true;
                        Found::Stale(*limits)
                    }
                }
                Some(Slot::Loading(cell)) => Found::Wait(Arc::clone(cell)),
                None => {
                    self.make_room(&mut slots, now);
                    let cell = Arc::new(OnceCell::new());
                    slots.insert(tenant_key, Slot::Loading(Arc::clone(&cell)));
                    Found::Wait(cell)
                }
            }
        };
        match found {
            Found::Limits(limits) => limits,
            Found::Stale(limits) => {
                self.refresh(Arc::clone(quotas), principal.clone(), tenant_key);
                limits
            }
            Found::Wait(cell) => self.first_lookup(quotas, principal, tenant_key, cell).await,
        }
    }

    /// A tenant's first lookup: one call, which every request of the tenant
    /// waits for. If the request running it goes away, the next waiter runs
    /// it instead.
    async fn first_lookup(
        &self,
        quotas: &Arc<dyn QuotaLimiter>,
        principal: &Principal,
        tenant_key: [u8; 32],
        cell: Arc<OnceCell<Lookup>>,
    ) -> Option<TenantOverride> {
        let ttl = self.inner.config.ttl;
        let lookup = *cell
            .get_or_init(|| async {
                match self.ask(quotas, principal, tenant_key).await {
                    Some(limits) => Lookup {
                        limits,
                        fresh_for: ttl,
                    },
                    None => Lookup {
                        limits: None,
                        fresh_for: ttl.min(FAILED_LOOKUP_RETRY),
                    },
                }
            })
            .await;
        let mut slots = self.lock();
        if matches!(slots.get(&tenant_key), Some(Slot::Loading(loading)) if Arc::ptr_eq(loading, &cell))
        {
            slots.insert(
                tenant_key,
                Slot::Ready {
                    limits: lookup.limits,
                    expires_at: Instant::now() + lookup.fresh_for,
                    refreshing: false,
                },
            );
        }
        lookup.limits
    }

    /// Asks again for a tenant whose answer expired, off the request path;
    /// the expired answer serves until this one lands, and stays when the
    /// call fails.
    fn refresh(&self, quotas: Arc<dyn QuotaLimiter>, principal: Principal, tenant_key: [u8; 32]) {
        let mut refresh = Refresh {
            cache: self.clone(),
            tenant_key,
            answer: None,
        };
        tokio::spawn(async move {
            let answer = refresh.cache.ask(&quotas, &principal, tenant_key).await;
            refresh.answered(answer);
        });
    }

    /// One bounded hook call: `Some(answer)`, or `None` when it failed or
    /// ran out of time (logged and counted).
    async fn ask(
        &self,
        quotas: &Arc<dyn QuotaLimiter>,
        principal: &Principal,
        tenant_key: [u8; 32],
    ) -> Option<Option<TenantOverride>> {
        let request = TenantLimitsRequest {
            principal: principal.clone(),
            tenant_scope: TenantScope::from_key(Some(tenant_key)),
        };
        let partition = self.inner.config.partition;
        match tokio::time::timeout(self.inner.config.hook_time, quotas.tenant_limits(&request))
            .await
        {
            Ok(Ok(limits)) => Some(
                limits
                    .as_ref()
                    .map(|limits| TenantOverride::from_hook(limits, partition)),
            ),
            Ok(Err(error)) => {
                warn!(%error, "Enterprise quota hook failed to name a tenant's gateway limits; keeping the last limits or the defaults");
                self.inner.fallbacks.fetch_add(1, Ordering::Relaxed);
                None
            }
            Err(_) => {
                warn!("Enterprise quota hook timed out naming a tenant's gateway limits; keeping the last limits or the defaults");
                self.inner.fallbacks.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Before a new tenant is cached: when the cache is full, forget expired
    /// answers, then the answer closest to expiry.
    fn make_room(&self, slots: &mut HashMap<[u8; 32], Slot>, now: Instant) {
        let capacity = self.inner.config.capacity;
        if slots.len() < capacity {
            return;
        }
        slots.retain(|_, slot| {
            !matches!(slot, Slot::Ready { expires_at, refreshing: false, .. } if *expires_at <= now)
        });
        if slots.len() < capacity {
            return;
        }
        let oldest = slots
            .iter()
            .filter_map(|(key, slot)| match slot {
                Slot::Ready { expires_at, .. } => Some((*expires_at, *key)),
                Slot::Loading(_) => None,
            })
            .min()
            .map(|(_, key)| key);
        if let Some(key) = oldest {
            slots.remove(&key);
        }
    }

    /// The fallback counter, for the gateway's Prometheus exposition.
    pub fn render_prometheus(&self, output: &mut String) {
        use std::fmt::Write;
        let _ = writeln!(
            output,
            "# HELP {FALLBACKS_METRIC} Tenant limit lookups that kept the last limits or used the defaults because the quota hook failed or timed out."
        );
        let _ = writeln!(output, "# TYPE {FALLBACKS_METRIC} counter");
        let _ = writeln!(output, "{FALLBACKS_METRIC} {}", self.fallbacks());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use izwi_hooks::recording::RecordingHooks;

    fn defaults() -> EffectiveLimits {
        EffectiveLimits {
            rate: RateLimits {
                requests_per_minute: 600,
                burst_requests: 64,
                tokens_per_minute: Some(1_000),
            },
            max_concurrent: 8,
        }
    }

    fn acme() -> (Principal, [u8; 32]) {
        let principal = Principal {
            id: "key-acme".to_string(),
            display_name: None,
            tenant_id: Some("acme".to_string()),
            roles: vec!["inference".to_string()],
            attributes: Default::default(),
        };
        let key = TenantScope::for_principal(&principal).key().unwrap();
        (principal, key)
    }

    fn quotas(recorder: &RecordingHooks) -> Arc<dyn QuotaLimiter> {
        Arc::new(recorder.clone())
    }

    fn rpm(limits: u32) -> TenantLimits {
        TenantLimits {
            requests_per_minute: Some(limits),
            ..Default::default()
        }
    }

    /// The request rate cached for `key` once no call is refreshing it.
    fn settled_rpm(cache: &GatewayTenantLimits, key: [u8; 32]) -> Option<u32> {
        match cache.lock().get(&key) {
            Some(Slot::Ready {
                limits,
                refreshing: false,
                ..
            }) => limits.and_then(|limits| limits.requests_per_minute),
            _ => None,
        }
    }

    async fn eventually(mut done: impl FnMut() -> bool) {
        for _ in 0..200 {
            if done() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("the condition never held");
    }

    #[test]
    fn an_override_is_clamped_to_the_caps_and_divided_by_the_partition() {
        let partition = FleetPartition::new(0, 2).ok();
        let limits = TenantOverride::from_hook(
            &TenantLimits {
                requests_per_minute: Some(100),
                burst_requests: Some(0),
                tokens_per_minute: Some(u32::MAX),
                max_concurrent: Some(10),
            },
            partition,
        )
        .apply(defaults(), 4);
        assert_eq!(limits.rate.requests_per_minute, 50);
        assert_eq!(limits.rate.burst_requests, 1, "0 counts as 1");
        assert_eq!(
            limits.rate.tokens_per_minute,
            Some(MAX_GATEWAY_TENANT_TOKENS_PER_MINUTE / 2)
        );
        assert_eq!(limits.max_concurrent, 4, "held to the owned-work cap");

        let unpartitioned = TenantOverride::from_hook(
            &TenantLimits {
                requests_per_minute: Some(u32::MAX),
                tokens_per_minute: Some(0),
                max_concurrent: Some(3),
                ..Default::default()
            },
            None,
        )
        .apply(defaults(), 16);
        assert_eq!(
            unpartitioned.rate.requests_per_minute,
            MAX_GATEWAY_TENANT_REQUESTS_PER_MINUTE
        );
        assert_eq!(unpartitioned.rate.burst_requests, 64, "unnamed: default");
        assert_eq!(unpartitioned.rate.tokens_per_minute, None, "0 turns it off");
        assert_eq!(unpartitioned.max_concurrent, 3);
        assert_eq!(
            TenantOverride::default().apply(defaults(), 16),
            defaults(),
            "an empty override keeps every default"
        );
    }

    #[tokio::test]
    async fn the_hook_is_asked_once_per_tenant_until_the_ttl_passes() {
        let recorder = RecordingHooks::new();
        let (principal, key) = acme();
        recorder.set_tenant_limits(TenantScope::from_key(Some(key)), rpm(7));
        let cache = GatewayTenantLimits::new(
            GatewayTenantLimitsConfig::default().with_ttl(Duration::from_millis(50)),
        );
        let quotas = quotas(&recorder);
        for _ in 0..3 {
            let found = cache.resolve(&quotas, &principal, key).await.unwrap();
            assert_eq!(found.requests_per_minute, Some(7));
        }
        assert_eq!(recorder.tenant_limits_requests().len(), 1);
        let asked = &recorder.tenant_limits_requests()[0];
        assert_eq!(asked.principal, principal);
        assert_eq!(asked.tenant_scope, TenantScope::for_tenant("acme"));

        // After the TTL the old answer serves while one call refreshes it.
        recorder.set_tenant_limits(TenantScope::from_key(Some(key)), rpm(9));
        tokio::time::sleep(Duration::from_millis(60)).await;
        let stale = cache.resolve(&quotas, &principal, key).await.unwrap();
        assert_eq!(stale.requests_per_minute, Some(7));
        eventually(|| settled_rpm(&cache, key) == Some(9)).await;
        let refreshed = cache.resolve(&quotas, &principal, key).await.unwrap();
        assert_eq!(refreshed.requests_per_minute, Some(9));
        assert_eq!(recorder.tenant_limits_requests().len(), 2);
        assert_eq!(cache.fallbacks(), 0);
    }

    #[tokio::test]
    async fn concurrent_first_lookups_of_a_tenant_share_one_call() {
        let recorder = RecordingHooks::new();
        let (principal, key) = acme();
        recorder.set_tenant_limits(TenantScope::from_key(Some(key)), rpm(5));
        recorder.delay_tenant_limits(Duration::from_millis(100));
        let cache = GatewayTenantLimits::default();
        let quotas = quotas(&recorder);
        let lookups = (0..8).map(|_| cache.resolve(&quotas, &principal, key));
        for found in futures::future::join_all(lookups).await {
            assert_eq!(found.unwrap().requests_per_minute, Some(5));
        }
        assert_eq!(recorder.tenant_limits_requests().len(), 1);
    }

    #[tokio::test]
    async fn a_failed_lookup_uses_the_defaults_then_keeps_the_last_answer() {
        let recorder = RecordingHooks::new();
        let (principal, key) = acme();
        let cache = GatewayTenantLimits::new(
            GatewayTenantLimitsConfig::default().with_ttl(Duration::from_millis(30)),
        );
        let quotas = quotas(&recorder);

        // No answer yet: the defaults, counted.
        recorder.fail_tenant_limits();
        assert_eq!(cache.resolve(&quotas, &principal, key).await, None);
        assert_eq!(cache.fallbacks(), 1);

        // The hook recovers: its answer lands once the failure's retry is
        // due.
        recorder.allow_all();
        recorder.set_tenant_limits(TenantScope::from_key(Some(key)), rpm(3));
        tokio::time::sleep(Duration::from_millis(40)).await;
        let _ = cache.resolve(&quotas, &principal, key).await;
        eventually(|| settled_rpm(&cache, key) == Some(3)).await;
        let found = cache.resolve(&quotas, &principal, key).await;
        assert_eq!(found.and_then(|limits| limits.requests_per_minute), Some(3));

        // It fails again: the last answer stays.
        recorder.fail_tenant_limits();
        tokio::time::sleep(Duration::from_millis(40)).await;
        let _ = cache.resolve(&quotas, &principal, key).await;
        eventually(|| cache.fallbacks() == 2).await;
        let kept = cache.resolve(&quotas, &principal, key).await;
        assert_eq!(kept.and_then(|limits| limits.requests_per_minute), Some(3));
    }

    #[tokio::test]
    async fn a_slow_hook_is_cut_off_and_the_defaults_used() {
        let recorder = RecordingHooks::new();
        let (principal, key) = acme();
        recorder.set_tenant_limits(TenantScope::from_key(Some(key)), rpm(3));
        recorder.delay_tenant_limits(Duration::from_secs(5));
        let cache = GatewayTenantLimits::new(
            GatewayTenantLimitsConfig::default().with_hook_time(Duration::from_millis(20)),
        );
        let started = Instant::now();
        assert_eq!(
            cache.resolve(&quotas(&recorder), &principal, key).await,
            None
        );
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(cache.fallbacks(), 1);
    }

    /// Names a request rate once, then panics.
    struct PanicsAfterFirst(std::sync::atomic::AtomicUsize);

    #[async_trait::async_trait]
    impl QuotaLimiter for PanicsAfterFirst {
        async fn evaluate(
            &self,
            _request: &izwi_hooks::QuotaRequest,
        ) -> izwi_hooks::HookResult<izwi_hooks::QuotaDecision> {
            Ok(izwi_hooks::QuotaDecision::allow())
        }

        async fn tenant_limits(
            &self,
            _request: &TenantLimitsRequest,
        ) -> izwi_hooks::HookResult<Option<TenantLimits>> {
            if self.0.fetch_add(1, Ordering::SeqCst) > 0 {
                panic!("tenant limits hook panicked");
            }
            Ok(Some(rpm(4)))
        }
    }

    #[tokio::test]
    async fn a_refresh_that_panics_keeps_the_last_answer_and_is_retried() {
        let (principal, key) = acme();
        let hook = Arc::new(PanicsAfterFirst(Default::default()));
        let quotas: Arc<dyn QuotaLimiter> = hook.clone();
        let cache = GatewayTenantLimits::new(
            GatewayTenantLimitsConfig::default().with_ttl(Duration::from_millis(20)),
        );
        assert_eq!(
            cache
                .resolve(&quotas, &principal, key)
                .await
                .and_then(|limits| limits.requests_per_minute),
            Some(4)
        );
        tokio::time::sleep(Duration::from_millis(30)).await;
        let _ = cache.resolve(&quotas, &principal, key).await;
        eventually(|| hook.0.load(Ordering::SeqCst) == 2).await;
        // The slot is settled again, keeping the last answer...
        eventually(|| settled_rpm(&cache, key) == Some(4)).await;
        // ...and asked again once the retry is due.
        tokio::time::sleep(Duration::from_millis(30)).await;
        let _ = cache.resolve(&quotas, &principal, key).await;
        eventually(|| hook.0.load(Ordering::SeqCst) == 3).await;
    }

    #[tokio::test]
    async fn the_cache_holds_at_most_its_capacity() {
        let recorder = RecordingHooks::new();
        let cache = GatewayTenantLimits::new(GatewayTenantLimitsConfig::default().with_capacity(2));
        let quotas = quotas(&recorder);
        let (principal, _) = acme();
        for tenant in 0..5u8 {
            cache.resolve(&quotas, &principal, [tenant; 32]).await;
            assert!(cache.lock().len() <= 2);
        }
        assert_eq!(recorder.tenant_limits_requests().len(), 5);
    }
}
