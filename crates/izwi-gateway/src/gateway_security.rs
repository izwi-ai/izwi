//! Fail-closed authentication and ingress policy for the public gateway.
//!
//! Local/desktop serving does not use this module. Gateway credentials are
//! resolved from an `env:` or `file:` reference so bearer secrets never become
//! command-line arguments or part of a derived `Debug` representation.

use axum::http::{header, HeaderMap};
use izwi_hooks::{HookMetadata, Principal};
use izwi_serving_protocol::secret_file::{file_reference_path, read_secret_file, SecretFileError};
use std::fmt;
use std::net::IpAddr;
use std::sync::Arc;

use crate::config::GatewayServeConfig;

pub const DEFAULT_GATEWAY_MAX_CHAT_BODY_BYTES: usize = 1024 * 1024;
pub const MAX_GATEWAY_CHAT_BODY_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_GATEWAY_REQUEST_ID_BYTES: usize = 128;

const MIN_GATEWAY_CHAT_BODY_BYTES: usize = 1024;
const MIN_API_KEY_BYTES: usize = 16;
const MAX_API_KEY_BYTES: usize = 4096;
const MAX_SECRET_REF_BYTES: usize = 128;
const MAX_IDENTITY_BYTES: usize = 128;
const DEFAULT_API_KEY_REF: &str = "env:IZWI_GATEWAY_API_KEY";
const DEFAULT_PRINCIPAL_ID: &str = "gateway-api-key";
const DEFAULT_TENANT_ID: &str = "default";

const API_KEY_REF_ENV: &str = "IZWI_GATEWAY_API_KEY_REF";
const METRICS_API_KEY_REF_ENV: &str = "IZWI_GATEWAY_METRICS_API_KEY_REF";
const ADMIN_API_KEY_REF_ENV: &str = "IZWI_GATEWAY_ADMIN_API_KEY_REF";
const PRINCIPAL_ID_ENV: &str = "IZWI_GATEWAY_API_PRINCIPAL_ID";
const TENANT_ID_ENV: &str = "IZWI_GATEWAY_TENANT_ID";
const MAX_CHAT_BODY_ENV: &str = "IZWI_GATEWAY_MAX_CHAT_BODY_BYTES";
const TRUSTED_INGRESS_TLS_ENV: &str = "IZWI_GATEWAY_TRUSTED_INGRESS_TLS";

#[derive(Clone)]
pub struct GatewayPerimeterConfig {
    api_key: Arc<[u8]>,
    api_key_ref: Arc<str>,
    metrics_api_key: Option<Arc<[u8]>>,
    metrics_api_key_ref: Option<Arc<str>>,
    admin_api_key: Option<Arc<[u8]>>,
    admin_api_key_ref: Option<Arc<str>>,
    principal: Principal,
    max_chat_body_bytes: usize,
    trusted_ingress_tls: bool,
}

impl fmt::Debug for GatewayPerimeterConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GatewayPerimeterConfig")
            .field("api_key", &"[REDACTED]")
            .field("api_key_ref", &self.api_key_ref)
            .field(
                "metrics_api_key",
                &self.metrics_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("metrics_api_key_ref", &self.metrics_api_key_ref)
            .field(
                "admin_api_key",
                &self.admin_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("admin_api_key_ref", &self.admin_api_key_ref)
            .field("principal", &"[REDACTED]")
            .field("max_chat_body_bytes", &self.max_chat_body_bytes)
            .field("trusted_ingress_tls", &self.trusted_ingress_tls)
            .finish()
    }
}

impl GatewayPerimeterConfig {
    /// Resolve the public bearer credential and ingress policy from bounded
    /// environment configuration. Secret references are `env:VARIABLE` or
    /// `file:/absolute/path`, keeping secret bytes out of argv and config
    /// files.
    pub fn from_env() -> Result<Self, GatewayPerimeterConfigError> {
        let secret_ref =
            std::env::var(API_KEY_REF_ENV).unwrap_or_else(|_| DEFAULT_API_KEY_REF.to_string());
        let api_key = resolve_secret_ref(&secret_ref).map_err(|error| match error {
            SecretRefError::Reference => GatewayPerimeterConfigError::InvalidSecretReference,
            SecretRefError::Missing => GatewayPerimeterConfigError::MissingSecret,
            SecretRefError::Invalid => GatewayPerimeterConfigError::InvalidSecret,
        })?;
        let metrics_credential = optional_metrics_credential_from_env()?;
        let admin_credential = optional_admin_credential_from_env(&api_key)?;
        let principal_id = bounded_identity_env(PRINCIPAL_ID_ENV, DEFAULT_PRINCIPAL_ID)?;
        let tenant_id = bounded_identity_env(TENANT_ID_ENV, DEFAULT_TENANT_ID)?;
        let max_chat_body_bytes = bounded_body_limit_from_env()?;
        let trusted_ingress_tls = bool_from_env(TRUSTED_INGRESS_TLS_ENV)?;
        Self::new(
            api_key,
            secret_ref,
            principal_id,
            tenant_id,
            max_chat_body_bytes,
            trusted_ingress_tls,
            metrics_credential,
            admin_credential,
        )
    }

    /// Construct an isolated perimeter for router and process-boundary tests.
    /// Production startup always uses [`Self::from_env`].
    #[doc(hidden)]
    pub fn new_for_test(
        api_key: impl Into<String>,
        max_chat_body_bytes: usize,
    ) -> Result<Self, GatewayPerimeterConfigError> {
        Self::new(
            api_key.into(),
            "test-only".to_string(),
            "test-gateway-principal".to_string(),
            "test-tenant".to_string(),
            max_chat_body_bytes,
            true,
            None,
            None,
        )
    }

    #[doc(hidden)]
    pub fn with_metrics_api_key_for_test(
        mut self,
        metrics_api_key: impl Into<String>,
    ) -> Result<Self, GatewayPerimeterConfigError> {
        let metrics_api_key = metrics_api_key.into();
        validate_secret(&metrics_api_key)
            .map_err(|_| GatewayPerimeterConfigError::InvalidMetricsSecret)?;
        if constant_time_eq(metrics_api_key.as_bytes(), self.api_key.as_ref()) {
            return Err(GatewayPerimeterConfigError::ReusedMetricsSecret);
        }
        self.metrics_api_key = Some(Arc::from(metrics_api_key.into_bytes()));
        self.metrics_api_key_ref = Some(Arc::from("test-only"));
        Ok(self)
    }

    #[doc(hidden)]
    pub fn with_admin_api_key_for_test(
        mut self,
        admin_api_key: impl Into<String>,
    ) -> Result<Self, GatewayPerimeterConfigError> {
        let admin_api_key = admin_api_key.into();
        validate_secret(&admin_api_key)
            .map_err(|_| GatewayPerimeterConfigError::InvalidAdminSecret)?;
        if constant_time_eq(admin_api_key.as_bytes(), self.api_key.as_ref()) {
            return Err(GatewayPerimeterConfigError::ReusedAdminSecret);
        }
        self.admin_api_key = Some(Arc::from(admin_api_key.into_bytes()));
        self.admin_api_key_ref = Some(Arc::from("test-only"));
        Ok(self)
    }

    fn new(
        api_key: String,
        api_key_ref: String,
        principal_id: String,
        tenant_id: String,
        max_chat_body_bytes: usize,
        trusted_ingress_tls: bool,
        metrics_credential: Option<(String, String)>,
        admin_credential: Option<(String, String)>,
    ) -> Result<Self, GatewayPerimeterConfigError> {
        validate_secret(&api_key)?;
        if metrics_credential
            .as_ref()
            .is_some_and(|(metrics_api_key, _)| {
                constant_time_eq(metrics_api_key.as_bytes(), api_key.as_bytes())
            })
        {
            return Err(GatewayPerimeterConfigError::ReusedMetricsSecret);
        }
        if admin_credential.as_ref().is_some_and(|(admin_api_key, _)| {
            constant_time_eq(admin_api_key.as_bytes(), api_key.as_bytes())
        }) {
            return Err(GatewayPerimeterConfigError::ReusedAdminSecret);
        }
        if !(MIN_GATEWAY_CHAT_BODY_BYTES..=MAX_GATEWAY_CHAT_BODY_BYTES)
            .contains(&max_chat_body_bytes)
        {
            return Err(GatewayPerimeterConfigError::InvalidBodyLimit);
        }
        let mut attributes = HookMetadata::new();
        attributes.insert("scope".to_string(), "inference".to_string());
        attributes.insert("credential_type".to_string(), "api_key".to_string());
        Ok(Self {
            api_key: Arc::from(api_key.into_bytes()),
            api_key_ref: Arc::from(api_key_ref),
            metrics_api_key: metrics_credential
                .as_ref()
                .map(|(secret, _)| Arc::from(secret.as_bytes())),
            metrics_api_key_ref: metrics_credential.map(|(_, secret_ref)| Arc::from(secret_ref)),
            admin_api_key: admin_credential
                .as_ref()
                .map(|(secret, _)| Arc::from(secret.as_bytes())),
            admin_api_key_ref: admin_credential.map(|(_, secret_ref)| Arc::from(secret_ref)),
            principal: Principal {
                id: principal_id,
                display_name: None,
                tenant_id: Some(tenant_id),
                roles: vec!["inference".to_string()],
                attributes,
            },
            max_chat_body_bytes,
            trusted_ingress_tls,
        })
    }

    pub fn authenticate(&self, headers: &HeaderMap) -> Option<Principal> {
        if !authenticate_bearer(headers, self.api_key.as_ref()) {
            return None;
        }
        Some(self.principal.clone())
    }

    /// The principal the perimeter key authenticates as.
    pub fn principal(&self) -> &Principal {
        &self.principal
    }

    /// Constant-time membership test of `candidate` against every perimeter
    /// credential. Scoped key provisioning uses this to reject material that
    /// would alias a perimeter credential.
    pub fn contains_credential(&self, candidate: &[u8]) -> bool {
        let matches_api_key = constant_time_eq(candidate, self.api_key.as_ref());
        let matches_metrics_key = self
            .metrics_api_key
            .as_ref()
            .is_some_and(|key| constant_time_eq(candidate, key.as_ref()));
        let matches_admin_key = self
            .admin_api_key
            .as_ref()
            .is_some_and(|key| constant_time_eq(candidate, key.as_ref()));
        matches_api_key || matches_metrics_key || matches_admin_key
    }

    pub fn metrics_enabled(&self) -> bool {
        self.metrics_api_key.is_some()
    }

    pub fn authenticate_metrics(&self, headers: &HeaderMap) -> bool {
        self.metrics_api_key
            .as_deref()
            .is_some_and(|expected| authenticate_bearer(headers, expected))
    }

    pub fn admin_enabled(&self) -> bool {
        self.admin_api_key.is_some()
    }

    pub fn authenticate_admin(&self, headers: &HeaderMap) -> bool {
        self.admin_api_key
            .as_deref()
            .is_some_and(|expected| authenticate_bearer(headers, expected))
    }

    pub fn max_chat_body_bytes(&self) -> usize {
        self.max_chat_body_bytes
    }

    pub fn validate_public_ingress(
        &self,
        serve_config: &GatewayServeConfig,
    ) -> Result<(), GatewayPerimeterConfigError> {
        if serve_config.cors_enabled
            && (serve_config.cors_origins.is_empty()
                || serve_config
                    .cors_origins
                    .iter()
                    .any(|origin| origin.trim() == "*"))
        {
            return Err(GatewayPerimeterConfigError::WildcardCors);
        }
        if serve_config.cors_enabled
            && serve_config
                .cors_origins
                .iter()
                .any(|origin| origin.parse::<axum::http::HeaderValue>().is_err())
        {
            return Err(GatewayPerimeterConfigError::InvalidCorsOrigin);
        }
        if !is_loopback_host(&serve_config.host) && !self.trusted_ingress_tls {
            return Err(GatewayPerimeterConfigError::UntrustedPlaintextBind);
        }
        Ok(())
    }
}

/// Parse and bound-check the single `Bearer <token>` authorization value
/// without comparing it to any expectation. The token charset is restricted
/// exactly as [`authenticate_bearer`] so downstream hash comparisons operate
/// on the same accepted language.
pub fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    let mut authorization_values = headers.get_all(header::AUTHORIZATION).iter();
    let value = authorization_values
        .next()
        .and_then(|value| value.to_str().ok())?;
    if authorization_values.next().is_some() {
        return None;
    }
    if value.len() > MAX_API_KEY_BYTES.saturating_add(7) {
        return None;
    }
    let (scheme, supplied) = value.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer")
        || supplied.is_empty()
        || supplied.len() > MAX_API_KEY_BYTES
        || supplied.chars().any(char::is_whitespace)
    {
        return None;
    }
    Some(supplied)
}

fn authenticate_bearer(headers: &HeaderMap, expected: &[u8]) -> bool {
    bearer_token(headers).is_some_and(|supplied| constant_time_eq(supplied.as_bytes(), expected))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum GatewayPerimeterConfigError {
    #[error(
        "gateway API key reference must be a bounded env:VARIABLE or file:/absolute/path reference"
    )]
    InvalidSecretReference,
    #[error("gateway API key reference names no set variable or readable file")]
    MissingSecret,
    #[error("gateway API key does not satisfy the bounded credential policy")]
    InvalidSecret,
    #[error("gateway metrics API key reference must be a bounded env:VARIABLE or file:/absolute/path reference")]
    InvalidMetricsSecretReference,
    #[error("gateway metrics API key reference names no set variable or readable file")]
    MissingMetricsSecret,
    #[error("gateway metrics API key does not satisfy the bounded credential policy")]
    InvalidMetricsSecret,
    #[error("gateway metrics API key must differ from the public inference key")]
    ReusedMetricsSecret,
    #[error("gateway admin API key reference must be a bounded env:VARIABLE or file:/absolute/path reference")]
    InvalidAdminSecretReference,
    #[error("gateway admin API key reference names no set variable or readable file")]
    MissingAdminSecret,
    #[error("gateway admin API key does not satisfy the bounded credential policy")]
    InvalidAdminSecret,
    #[error("gateway admin API key must differ from the public inference key")]
    ReusedAdminSecret,
    #[error("gateway principal or tenant identity is invalid")]
    InvalidIdentity,
    #[error("gateway chat body limit is outside the supported range")]
    InvalidBodyLimit,
    #[error("gateway trusted-ingress acknowledgement must be a boolean")]
    InvalidTrustedIngress,
    #[error("production gateway CORS requires an explicit origin allowlist")]
    WildcardCors,
    #[error("production gateway CORS contains an invalid origin")]
    InvalidCorsOrigin,
    #[error("non-loopback plaintext gateway binding requires IZWI_GATEWAY_TRUSTED_INGRESS_TLS=1")]
    UntrustedPlaintextBind,
}

fn optional_metrics_credential_from_env(
) -> Result<Option<(String, String)>, GatewayPerimeterConfigError> {
    let Some(secret_ref) = std::env::var_os(METRICS_API_KEY_REF_ENV) else {
        return Ok(None);
    };
    let secret_ref = secret_ref
        .into_string()
        .map_err(|_| GatewayPerimeterConfigError::InvalidMetricsSecretReference)?;
    let secret = resolve_secret_ref(&secret_ref).map_err(|error| match error {
        SecretRefError::Reference => GatewayPerimeterConfigError::InvalidMetricsSecretReference,
        SecretRefError::Missing => GatewayPerimeterConfigError::MissingMetricsSecret,
        SecretRefError::Invalid => GatewayPerimeterConfigError::InvalidMetricsSecret,
    })?;
    validate_secret(&secret).map_err(|_| GatewayPerimeterConfigError::InvalidMetricsSecret)?;
    Ok(Some((secret, secret_ref)))
}

fn optional_admin_credential_from_env(
    inference_key: &str,
) -> Result<Option<(String, String)>, GatewayPerimeterConfigError> {
    let Some(secret_ref) = std::env::var_os(ADMIN_API_KEY_REF_ENV) else {
        return Ok(None);
    };
    let secret_ref = secret_ref
        .into_string()
        .map_err(|_| GatewayPerimeterConfigError::InvalidAdminSecretReference)?;
    let secret = resolve_secret_ref(&secret_ref).map_err(|error| match error {
        SecretRefError::Reference => GatewayPerimeterConfigError::InvalidAdminSecretReference,
        SecretRefError::Missing => GatewayPerimeterConfigError::MissingAdminSecret,
        SecretRefError::Invalid => GatewayPerimeterConfigError::InvalidAdminSecret,
    })?;
    validate_secret(&secret).map_err(|_| GatewayPerimeterConfigError::InvalidAdminSecret)?;
    if constant_time_eq(secret.as_bytes(), inference_key.as_bytes()) {
        return Err(GatewayPerimeterConfigError::ReusedAdminSecret);
    }
    Ok(Some((secret, secret_ref)))
}

/// Why a secret reference did not yield a secret; each caller maps it to
/// its own credential's error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SecretRefError {
    Reference,
    Missing,
    Invalid,
}

/// The secret a reference names (`env:VARIABLE` or `file:/absolute/path`),
/// for credentials other modules configure.
pub fn resolve_secret_reference(secret_ref: &str) -> Result<String, String> {
    resolve_secret_ref(secret_ref).map_err(|error| match error {
        SecretRefError::Reference => format!("`{secret_ref}` is not an env: or file: reference"),
        SecretRefError::Missing => format!("`{secret_ref}` names no secret"),
        SecretRefError::Invalid => format!("`{secret_ref}` holds no valid secret"),
    })
}

/// The secret a reference names: `env:VARIABLE`, or `file:/absolute/path`
/// (a Docker or systemd secret; one trailing newline is ignored).
fn resolve_secret_ref(secret_ref: &str) -> Result<String, SecretRefError> {
    if secret_ref.is_empty() || secret_ref.len() > MAX_SECRET_REF_BYTES {
        return Err(SecretRefError::Reference);
    }
    if let Some(variable) = secret_ref.strip_prefix("env:") {
        if !valid_env_name(variable) {
            return Err(SecretRefError::Reference);
        }
        return std::env::var_os(variable)
            .ok_or(SecretRefError::Missing)?
            .into_string()
            .map_err(|_| SecretRefError::Invalid);
    }
    let path = file_reference_path(secret_ref).map_err(|_| SecretRefError::Reference)?;
    let file =
        read_secret_file(path, MAX_API_KEY_BYTES as u64 + 2).map_err(|error| match error {
            SecretFileError::Unavailable => SecretRefError::Missing,
            _ => SecretRefError::Invalid,
        })?;
    let secret = String::from_utf8(file.bytes).map_err(|_| SecretRefError::Invalid)?;
    Ok(secret.trim_end_matches(['\r', '\n']).to_string())
}

pub fn validate_secret(secret: &str) -> Result<(), GatewayPerimeterConfigError> {
    if !(MIN_API_KEY_BYTES..=MAX_API_KEY_BYTES).contains(&secret.len())
        || !secret.as_bytes().iter().all(|byte| byte.is_ascii_graphic())
    {
        return Err(GatewayPerimeterConfigError::InvalidSecret);
    }
    Ok(())
}

/// Shared bounded-identity policy for principal and tenant identifiers:
/// `[A-Za-z0-9_-.:]`, 1..=128 bytes.
pub fn valid_identity(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_IDENTITY_BYTES
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':'))
}

pub fn valid_env_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_SECRET_REF_BYTES.saturating_sub(4)
        && name.bytes().enumerate().all(|(index, byte)| {
            byte == b'_' || byte.is_ascii_alphabetic() || (index > 0 && byte.is_ascii_digit())
        })
}

fn bounded_identity_env(name: &str, default: &str) -> Result<String, GatewayPerimeterConfigError> {
    let value = std::env::var(name).unwrap_or_else(|_| default.to_string());
    if value.is_empty()
        || value.len() > MAX_IDENTITY_BYTES
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':'))
    {
        return Err(GatewayPerimeterConfigError::InvalidIdentity);
    }
    Ok(value)
}

fn bounded_body_limit_from_env() -> Result<usize, GatewayPerimeterConfigError> {
    match std::env::var(MAX_CHAT_BODY_ENV) {
        Ok(value) if value.len() <= 16 => value
            .parse::<usize>()
            .ok()
            .filter(|limit| {
                (MIN_GATEWAY_CHAT_BODY_BYTES..=MAX_GATEWAY_CHAT_BODY_BYTES).contains(limit)
            })
            .ok_or(GatewayPerimeterConfigError::InvalidBodyLimit),
        Ok(_) => Err(GatewayPerimeterConfigError::InvalidBodyLimit),
        Err(_) => Ok(DEFAULT_GATEWAY_MAX_CHAT_BODY_BYTES),
    }
}

fn bool_from_env(name: &str) -> Result<bool, GatewayPerimeterConfigError> {
    match std::env::var(name) {
        Ok(value) => izwi_serving_protocol::env::parse_bool(name, &value)
            .map_err(|_| GatewayPerimeterConfigError::InvalidTrustedIngress),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(GatewayPerimeterConfigError::InvalidTrustedIngress)
        }
    }
}

pub fn is_loopback_host(host: &str) -> bool {
    let host = host.trim().trim_start_matches('[').trim_end_matches(']');
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<IpAddr>()
            .is_ok_and(|address| address.is_loopback())
}

pub fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    let mut difference = left.len() ^ right.len();
    for index in 0..MAX_API_KEY_BYTES {
        difference |= usize::from(
            left.get(index).copied().unwrap_or_default()
                ^ right.get(index).copied().unwrap_or_default(),
        );
    }
    difference == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    const TEST_API_KEY: &str = "test-public-api-key-123456";
    const TEST_METRICS_KEY: &str = "test-metrics-api-key-654321";

    fn clear_gateway_security_env() {
        for name in [
            API_KEY_REF_ENV,
            METRICS_API_KEY_REF_ENV,
            "IZWI_TEST_GATEWAY_SECRET",
            "IZWI_TEST_GATEWAY_METRICS_SECRET",
            PRINCIPAL_ID_ENV,
            TENANT_ID_ENV,
            MAX_CHAT_BODY_ENV,
            TRUSTED_INGRESS_TLS_ENV,
        ] {
            std::env::remove_var(name);
        }
    }

    #[test]
    fn secret_references_can_name_a_secret_file() {
        let dir = std::env::temp_dir().join(format!(
            "izwi-gateway-secret-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("izwi_gateway_api_key");
        std::fs::write(&file, format!("{TEST_API_KEY}\n")).unwrap();

        assert_eq!(
            resolve_secret_ref(&format!("file:{}", file.display())).as_deref(),
            Ok(TEST_API_KEY)
        );
        assert_eq!(
            resolve_secret_ref(&format!("file:{}", dir.join("missing").display())),
            Err(SecretRefError::Missing)
        );
        for reference in ["file:relative/key", "vault:gateway", "env:", ""] {
            assert_eq!(
                resolve_secret_ref(reference),
                Err(SecretRefError::Reference),
                "{reference:?}"
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn gateway_api_key_is_resolved_only_through_bounded_environment_reference() {
        let _guard = crate::test_support::env_lock();
        clear_gateway_security_env();
        std::env::set_var(API_KEY_REF_ENV, "env:IZWI_TEST_GATEWAY_SECRET");
        std::env::set_var("IZWI_TEST_GATEWAY_SECRET", TEST_API_KEY);
        std::env::set_var(PRINCIPAL_ID_ENV, "service-principal");
        std::env::set_var(TENANT_ID_ENV, "tenant-a");
        std::env::set_var(MAX_CHAT_BODY_ENV, "4096");
        let config = GatewayPerimeterConfig::from_env().unwrap();
        assert_eq!(config.max_chat_body_bytes(), 4096);
        let debug = format!("{config:?}");
        assert!(!debug.contains(TEST_API_KEY));
        assert!(!debug.contains("service-principal"));
        assert!(!debug.contains("tenant-a"));

        std::env::set_var(API_KEY_REF_ENV, TEST_API_KEY);
        assert_eq!(
            GatewayPerimeterConfig::from_env().unwrap_err(),
            GatewayPerimeterConfigError::InvalidSecretReference
        );
        clear_gateway_security_env();
    }

    /// HYG-D9: the trusted-ingress switch uses the shared boolean vocabulary
    /// and still fails closed on anything else.
    #[test]
    fn trusted_ingress_uses_the_shared_boolean_vocabulary() {
        let _guard = crate::test_support::env_lock();
        clear_gateway_security_env();
        for (value, expected) in [("yes", Ok(true)), ("On", Ok(true)), ("0", Ok(false))] {
            std::env::set_var(TRUSTED_INGRESS_TLS_ENV, value);
            assert_eq!(bool_from_env(TRUSTED_INGRESS_TLS_ENV), expected, "{value}");
        }
        std::env::set_var(TRUSTED_INGRESS_TLS_ENV, "sure");
        assert_eq!(
            bool_from_env(TRUSTED_INGRESS_TLS_ENV),
            Err(GatewayPerimeterConfigError::InvalidTrustedIngress)
        );
        clear_gateway_security_env();
    }

    #[test]
    fn gateway_api_key_debug_is_secret_safe() {
        let config =
            GatewayPerimeterConfig::new_for_test(TEST_API_KEY, DEFAULT_GATEWAY_MAX_CHAT_BODY_BYTES)
                .unwrap();
        let debug = format!("{config:?}");
        assert!(debug.contains("[REDACTED]"));
        assert!(!debug.contains(TEST_API_KEY));
    }

    #[test]
    fn gateway_metrics_key_is_optional_separate_and_redacted() {
        let _guard = crate::test_support::env_lock();
        clear_gateway_security_env();
        std::env::set_var(API_KEY_REF_ENV, "env:IZWI_TEST_GATEWAY_SECRET");
        std::env::set_var("IZWI_TEST_GATEWAY_SECRET", TEST_API_KEY);
        std::env::set_var(
            METRICS_API_KEY_REF_ENV,
            "env:IZWI_TEST_GATEWAY_METRICS_SECRET",
        );
        std::env::set_var("IZWI_TEST_GATEWAY_METRICS_SECRET", TEST_METRICS_KEY);
        let config = GatewayPerimeterConfig::from_env().unwrap();
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer test-metrics-api-key-654321"),
        );
        assert!(config.metrics_enabled());
        assert!(config.authenticate_metrics(&headers));
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer test-public-api-key-123456"),
        );
        assert!(!config.authenticate_metrics(&headers));
        let debug = format!("{config:?}");
        assert!(debug.contains("[REDACTED]"));
        assert!(!debug.contains(TEST_API_KEY));
        assert!(!debug.contains(TEST_METRICS_KEY));

        std::env::set_var("IZWI_TEST_GATEWAY_METRICS_SECRET", TEST_API_KEY);
        assert_eq!(
            GatewayPerimeterConfig::from_env().unwrap_err(),
            GatewayPerimeterConfigError::ReusedMetricsSecret
        );
        clear_gateway_security_env();
    }

    #[test]
    fn gateway_metrics_key_absence_keeps_internal_scrape_disabled() {
        let config =
            GatewayPerimeterConfig::new_for_test(TEST_API_KEY, DEFAULT_GATEWAY_MAX_CHAT_BODY_BYTES)
                .unwrap();
        assert!(!config.metrics_enabled());
        assert!(!config.authenticate_metrics(&HeaderMap::new()));
    }

    #[test]
    fn gateway_api_key_rejects_values_that_cannot_be_an_authorization_token() {
        assert_eq!(
            GatewayPerimeterConfig::new_for_test(
                "test public api key",
                DEFAULT_GATEWAY_MAX_CHAT_BODY_BYTES,
            )
            .unwrap_err(),
            GatewayPerimeterConfigError::InvalidSecret
        );
    }

    #[test]
    fn gateway_bearer_authentication_is_exact_and_server_authored() {
        let config =
            GatewayPerimeterConfig::new_for_test(TEST_API_KEY, DEFAULT_GATEWAY_MAX_CHAT_BODY_BYTES)
                .unwrap();
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer test-public-api-key-123456"),
        );
        headers.insert("x-tenant-id", HeaderValue::from_static("forged-tenant"));
        headers.insert(
            "x-principal-id",
            HeaderValue::from_static("forged-principal"),
        );
        headers.insert("x-scopes", HeaderValue::from_static("admin"));

        let principal = config.authenticate(&headers).expect("key should match");
        assert_eq!(principal.id, "test-gateway-principal");
        assert_eq!(principal.tenant_id.as_deref(), Some("test-tenant"));
        assert_eq!(principal.roles, vec!["inference"]);
        assert_eq!(
            principal.attributes.get("scope").map(String::as_str),
            Some("inference")
        );

        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer test-public-api-key-123457"),
        );
        assert!(config.authenticate(&headers).is_none());
    }

    #[test]
    fn production_gateway_rejects_wildcard_cors_and_unacknowledged_public_http() {
        let strict = GatewayPerimeterConfig::new(
            TEST_API_KEY.to_string(),
            "test".to_string(),
            "principal".to_string(),
            "tenant".to_string(),
            DEFAULT_GATEWAY_MAX_CHAT_BODY_BYTES,
            false,
            None,
            None,
        )
        .unwrap();
        let defaults = GatewayServeConfig::default();
        let wildcard_cors = GatewayServeConfig {
            cors_enabled: true,
            cors_origins: vec!["*".to_string()],
            ..defaults.clone()
        };
        assert_eq!(
            strict.validate_public_ingress(&wildcard_cors),
            Err(GatewayPerimeterConfigError::WildcardCors)
        );

        let explicit_cors = GatewayServeConfig {
            host: "0.0.0.0".to_string(),
            cors_enabled: true,
            cors_origins: vec!["https://api.example.test".to_string()],
            ..defaults
        };
        assert_eq!(
            strict.validate_public_ingress(&explicit_cors),
            Err(GatewayPerimeterConfigError::UntrustedPlaintextBind)
        );

        let trusted_ingress = GatewayPerimeterConfig::new(
            TEST_API_KEY.to_string(),
            "test".to_string(),
            "principal".to_string(),
            "tenant".to_string(),
            DEFAULT_GATEWAY_MAX_CHAT_BODY_BYTES,
            true,
            None,
            None,
        )
        .unwrap();
        trusted_ingress
            .validate_public_ingress(&explicit_cors)
            .unwrap();

        let loopback = GatewayServeConfig {
            host: "127.0.0.1".to_string(),
            ..explicit_cors
        };
        strict.validate_public_ingress(&loopback).unwrap();
    }
}
