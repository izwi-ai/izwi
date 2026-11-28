//! The identity a gateway vouches for to an izwi-server.
//!
//! A gateway relays every caller's request to its izwi-server upstreams. So
//! that each server stores a caller's records under the same tenant the
//! caller has when it reaches a server directly, and so the server's own
//! hooks (policy, quotas, data governance) see the real tenant, the gateway
//! names the principal it authenticated in [`GATEWAY_PRINCIPAL_HEADER`] and
//! signs it in [`GATEWAY_SIGNATURE_HEADER`] with a key only the gateway and
//! its servers hold (`IZWI_GATEWAY_IDENTITY_KEY_REF` on the gateway; the
//! server names the keys it trusts in its own configuration). The signature binds the
//! method, the path and query, and the time, so a captured pair is good for
//! one route for a minute at most.
//!
//! The body is not signed: it streams. Gateway and servers need clocks that
//! agree to within [`MAX_GATEWAY_IDENTITY_SKEW`].

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::http::{HeaderMap, HeaderName, HeaderValue};
use base64::Engine as _;
use hmac::{Hmac, KeyInit, Mac};
use izwi_hooks::{HookMetadata, Principal};
use serde::{Deserialize, Serialize};
use sha2::Sha256;

type HmacSha256 = Hmac<Sha256>;

/// The principal the gateway vouches for: base64url (no padding) JSON.
pub const GATEWAY_PRINCIPAL_HEADER: &str = "x-izwi-gateway-principal";
/// `v1=<hex HMAC-SHA256(key, method \n path?query \n principal header)>`.
pub const GATEWAY_SIGNATURE_HEADER: &str = "x-izwi-gateway-signature";
/// Env var naming the gateway's signing key (`env:` or `file:` reference).
pub const GATEWAY_IDENTITY_KEY_REF_ENV: &str = "IZWI_GATEWAY_IDENTITY_KEY_REF";
/// How far a signature's time may be from the server's clock.
pub const MAX_GATEWAY_IDENTITY_SKEW: Duration = Duration::from_secs(60);
/// Attribute on every principal a gateway vouched for: the gateway already
/// admitted the request, so a policy hook must not count it against the
/// tenant's rate again.
pub const GATEWAY_ADMITTED_ATTRIBUTE: &str = "izwi.gateway_admitted";
const MIN_KEY_BYTES: usize = 32;
const MAX_PRINCIPAL_HEADER_BYTES: usize = 4096;
const MAX_ROLES: usize = 32;

#[derive(Debug, Serialize, Deserialize)]
struct Assertion {
    v: u8,
    id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tenant_id: Option<String>,
    #[serde(default)]
    roles: Vec<String>,
    cid: String,
    iat: u64,
}

/// A key shared by a gateway and its servers.
#[derive(Clone)]
pub struct GatewayIdentityKey(std::sync::Arc<[u8]>);

impl std::fmt::Debug for GatewayIdentityKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GatewayIdentityKey(<redacted>)")
    }
}

impl GatewayIdentityKey {
    pub fn new(secret: &[u8]) -> Result<Self, String> {
        if secret.len() < MIN_KEY_BYTES {
            return Err(format!(
                "a gateway identity key needs at least {MIN_KEY_BYTES} bytes"
            ));
        }
        Ok(Self(std::sync::Arc::from(secret)))
    }

    /// The key a secret reference names.
    pub fn from_ref(secret_ref: &str) -> Result<Self, String> {
        let secret = crate::gateway_security::resolve_secret_reference(secret_ref)?;
        Self::new(secret.as_bytes())
    }

    fn mac(&self, method: &str, path_and_query: &str, principal: &str) -> HmacSha256 {
        let mut mac = HmacSha256::new_from_slice(&self.0).expect("HMAC takes any key length");
        mac.update(method.as_bytes());
        mac.update(b"\n");
        mac.update(path_and_query.as_bytes());
        mac.update(b"\n");
        mac.update(principal.as_bytes());
        mac
    }
}

/// The gateway's signer, from `IZWI_GATEWAY_IDENTITY_KEY_REF` (unset: the
/// gateway vouches for nobody, as before).
pub fn gateway_signer_from_env() -> Result<Option<GatewayIdentityKey>, String> {
    match std::env::var(GATEWAY_IDENTITY_KEY_REF_ENV) {
        Ok(secret_ref) => GatewayIdentityKey::from_ref(secret_ref.trim())
            .map(Some)
            .map_err(|error| format!("{GATEWAY_IDENTITY_KEY_REF_ENV}: {error}")),
        Err(_) => Ok(None),
    }
}

/// The keys a server trusts: comma-separated secret references, so a key
/// can be rotated (add the new one on every server, switch the gateway,
/// then drop the old one).
pub fn gateway_keys_from_refs(refs: &str) -> Result<Vec<GatewayIdentityKey>, String> {
    refs.split(',')
        .map(str::trim)
        .filter(|secret_ref| !secret_ref.is_empty())
        .map(GatewayIdentityKey::from_ref)
        .collect()
}

/// The headers vouching for `context`'s principal on a request of `method`
/// to `url` (the upstream URL; its path and query are signed). Nothing
/// when the gateway has no identity key.
pub fn vouch(
    key: Option<&GatewayIdentityKey>,
    context: &crate::api::request_context::RequestContext,
    method: &str,
    url: &str,
) -> Vec<(HeaderName, HeaderValue)> {
    let Some(key) = key else {
        return Vec::new();
    };
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return Vec::new();
    };
    let path_and_query = match parsed.query() {
        Some(query) => format!("{}?{query}", parsed.path()),
        None => parsed.path().to_string(),
    };
    vouch_path(Some(key), context, method, &path_and_query)
}

/// [`vouch`] for a request whose path and query are already known.
pub fn vouch_path(
    key: Option<&GatewayIdentityKey>,
    context: &crate::api::request_context::RequestContext,
    method: &str,
    path_and_query: &str,
) -> Vec<(HeaderName, HeaderValue)> {
    let Some(key) = key else {
        return Vec::new();
    };
    sign(
        key,
        &context.principal,
        &context.correlation_id,
        method,
        path_and_query,
    )
    .into()
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// The two headers vouching for `principal` on a request of `method` to
/// `path_and_query` (as the upstream sees them).
pub fn sign(
    key: &GatewayIdentityKey,
    principal: &Principal,
    correlation_id: &str,
    method: &str,
    path_and_query: &str,
) -> [(HeaderName, HeaderValue); 2] {
    sign_at(
        key,
        principal,
        correlation_id,
        method,
        path_and_query,
        now_secs(),
    )
}

fn sign_at(
    key: &GatewayIdentityKey,
    principal: &Principal,
    correlation_id: &str,
    method: &str,
    path_and_query: &str,
    iat: u64,
) -> [(HeaderName, HeaderValue); 2] {
    let assertion = Assertion {
        v: 1,
        id: principal.id.clone(),
        tenant_id: principal.tenant_id.clone(),
        roles: principal.roles.clone(),
        cid: correlation_id.to_string(),
        iat,
    };
    let encoded = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .encode(serde_json::to_vec(&assertion).expect("an assertion serializes"));
    let signature = key
        .mac(method, path_and_query, &encoded)
        .finalize()
        .into_bytes();
    [
        (
            HeaderName::from_static(GATEWAY_PRINCIPAL_HEADER),
            HeaderValue::from_str(&encoded).expect("base64url is a valid header value"),
        ),
        (
            HeaderName::from_static(GATEWAY_SIGNATURE_HEADER),
            HeaderValue::from_str(&format!("v1={}", hex::encode(signature)))
                .expect("hex is a valid header value"),
        ),
    ]
}

/// Why a request's gateway identity was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GatewayIdentityError {
    /// A principal without a signature, a signature without a principal, or
    /// more than one of either.
    Incomplete,
    /// The request names a gateway identity but this server trusts no
    /// gateway key.
    Untrusted,
    /// No trusted key made this signature, or it is malformed.
    BadSignature,
    /// The signature's time is too far from this server's clock.
    Expired,
    /// The principal is malformed.
    Malformed,
}

impl std::fmt::Display for GatewayIdentityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Incomplete => "gateway identity headers must come as one signed pair",
            Self::Untrusted => "this server trusts no gateway identity",
            Self::BadSignature => "gateway identity signature is not valid",
            Self::Expired => "gateway identity signature has expired",
            Self::Malformed => "gateway identity is malformed",
        })
    }
}

/// The principal a trusted gateway vouches for on this request, `None` when
/// the request names none, or why the identity it names is refused.
pub fn verify(
    keys: &[GatewayIdentityKey],
    method: &str,
    path_and_query: &str,
    headers: &HeaderMap,
) -> Result<Option<Principal>, GatewayIdentityError> {
    verify_at(keys, method, path_and_query, headers, now_secs())
}

fn verify_at(
    keys: &[GatewayIdentityKey],
    method: &str,
    path_and_query: &str,
    headers: &HeaderMap,
    now: u64,
) -> Result<Option<Principal>, GatewayIdentityError> {
    let principal = single(headers, GATEWAY_PRINCIPAL_HEADER)?;
    let signature = single(headers, GATEWAY_SIGNATURE_HEADER)?;
    let (principal, signature) = match (principal, signature) {
        (None, None) => return Ok(None),
        (Some(principal), Some(signature)) => (principal, signature),
        _ => return Err(GatewayIdentityError::Incomplete),
    };
    if keys.is_empty() {
        return Err(GatewayIdentityError::Untrusted);
    }
    if principal.len() > MAX_PRINCIPAL_HEADER_BYTES {
        return Err(GatewayIdentityError::Malformed);
    }
    let signature = signature
        .strip_prefix("v1=")
        .and_then(|hex_signature| hex::decode(hex_signature).ok())
        .ok_or(GatewayIdentityError::BadSignature)?;
    if !keys.iter().any(|key| {
        key.mac(method, path_and_query, principal)
            .verify_slice(&signature)
            .is_ok()
    }) {
        return Err(GatewayIdentityError::BadSignature);
    }
    let assertion: Assertion = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(principal)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .ok_or(GatewayIdentityError::Malformed)?;
    if now.abs_diff(assertion.iat) > MAX_GATEWAY_IDENTITY_SKEW.as_secs() {
        return Err(GatewayIdentityError::Expired);
    }
    let valid_name = |value: &str| !value.is_empty() && value.len() <= 256 && !value.contains('/');
    if assertion.v != 1
        || !valid_name(&assertion.id)
        || assertion
            .tenant_id
            .as_deref()
            .is_some_and(|tenant| !valid_name(tenant))
        || assertion.roles.len() > MAX_ROLES
    {
        return Err(GatewayIdentityError::Malformed);
    }
    let mut attributes = HookMetadata::new();
    attributes.insert(
        "credential_type".to_string(),
        "gateway_assertion".to_string(),
    );
    attributes.insert(GATEWAY_ADMITTED_ATTRIBUTE.to_string(), "true".to_string());
    attributes.insert("gateway_correlation_id".to_string(), assertion.cid);
    Ok(Some(Principal {
        id: assertion.id,
        display_name: None,
        tenant_id: assertion.tenant_id,
        roles: assertion.roles,
        attributes,
    }))
}

fn single<'a>(headers: &'a HeaderMap, name: &str) -> Result<Option<&'a str>, GatewayIdentityError> {
    let mut values = headers.get_all(name).iter();
    let Some(value) = values.next() else {
        return Ok(None);
    };
    if values.next().is_some() {
        return Err(GatewayIdentityError::Incomplete);
    }
    value
        .to_str()
        .map(Some)
        .map_err(|_| GatewayIdentityError::Malformed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(byte: u8) -> GatewayIdentityKey {
        GatewayIdentityKey::new(&[byte; 32]).unwrap()
    }

    fn tenant() -> Principal {
        Principal {
            id: "key-1".into(),
            display_name: Some("dropped".into()),
            tenant_id: Some("acme".into()),
            roles: vec!["inference".into()],
            attributes: [("izwi.forged".to_string(), "x".to_string())].into(),
        }
    }

    fn headers(pairs: [(HeaderName, HeaderValue); 2]) -> HeaderMap {
        let mut headers = HeaderMap::new();
        for (name, value) in pairs {
            headers.insert(name, value);
        }
        headers
    }

    #[test]
    fn a_signed_principal_verifies_with_its_tenant_and_roles() {
        let signed = headers(sign(
            &key(1),
            &tenant(),
            "cid-1",
            "POST",
            "/v1/files?purpose=batch",
        ));
        let principal = verify(&[key(1)], "POST", "/v1/files?purpose=batch", &signed)
            .unwrap()
            .unwrap();
        assert_eq!(principal.id, "key-1");
        assert_eq!(principal.tenant_id.as_deref(), Some("acme"));
        assert_eq!(principal.roles, vec!["inference"]);
        assert_eq!(
            principal
                .attributes
                .get(GATEWAY_ADMITTED_ATTRIBUTE)
                .map(String::as_str),
            Some("true")
        );
        assert!(!principal.attributes.contains_key("izwi.forged"));
    }

    #[test]
    fn no_headers_is_no_identity() {
        assert_eq!(
            verify(&[key(1)], "GET", "/v1/files", &HeaderMap::new()),
            Ok(None)
        );
        assert_eq!(verify(&[], "GET", "/v1/files", &HeaderMap::new()), Ok(None));
    }

    #[test]
    fn a_signature_binds_the_method_path_and_query() {
        let signed = headers(sign(&key(1), &tenant(), "c", "GET", "/v1/files?after=a"));
        for (method, path) in [
            ("DELETE", "/v1/files?after=a"),
            ("GET", "/v1/files/other"),
            ("GET", "/v1/files?after=b"),
        ] {
            assert_eq!(
                verify(&[key(1)], method, path, &signed),
                Err(GatewayIdentityError::BadSignature),
                "{method} {path}"
            );
        }
    }

    #[test]
    fn only_a_trusted_key_verifies_and_rotation_accepts_either() {
        let signed = headers(sign(&key(2), &tenant(), "c", "GET", "/v1/files"));
        assert_eq!(
            verify(&[key(1)], "GET", "/v1/files", &signed),
            Err(GatewayIdentityError::BadSignature)
        );
        assert!(verify(&[key(1), key(2)], "GET", "/v1/files", &signed)
            .unwrap()
            .is_some());
        assert_eq!(
            verify(&[], "GET", "/v1/files", &signed),
            Err(GatewayIdentityError::Untrusted)
        );
    }

    #[test]
    fn an_old_or_future_signature_is_expired() {
        let now = now_secs();
        for iat in [now - 120, now + 120] {
            let signed = headers(sign_at(&key(1), &tenant(), "c", "GET", "/v1/files", iat));
            assert_eq!(
                verify_at(&[key(1)], "GET", "/v1/files", &signed, now),
                Err(GatewayIdentityError::Expired)
            );
        }
    }

    #[test]
    fn half_a_pair_or_a_tampered_principal_is_refused() {
        let [principal, signature] = sign(&key(1), &tenant(), "c", "GET", "/v1/files");
        let mut only_principal = HeaderMap::new();
        only_principal.insert(principal.0.clone(), principal.1.clone());
        assert_eq!(
            verify(&[key(1)], "GET", "/v1/files", &only_principal),
            Err(GatewayIdentityError::Incomplete)
        );
        let mut only_signature = HeaderMap::new();
        only_signature.insert(signature.0.clone(), signature.1.clone());
        assert_eq!(
            verify(&[key(1)], "GET", "/v1/files", &only_signature),
            Err(GatewayIdentityError::Incomplete)
        );
        let mut forged = tenant();
        forged.tenant_id = Some("globex".into());
        let [forged_principal, _] = sign(&key(9), &forged, "c", "GET", "/v1/files");
        let mut tampered = HeaderMap::new();
        tampered.insert(forged_principal.0, forged_principal.1);
        tampered.insert(signature.0, signature.1);
        assert_eq!(
            verify(&[key(1)], "GET", "/v1/files", &tampered),
            Err(GatewayIdentityError::BadSignature)
        );
    }

    #[test]
    fn a_principal_that_could_name_another_scope_is_malformed() {
        let mut nested = tenant();
        nested.tenant_id = Some("principal:local-anonymous/gateway:abc".into());
        let signed = headers(sign(&key(1), &nested, "c", "GET", "/v1/files"));
        assert_eq!(
            verify(&[key(1)], "GET", "/v1/files", &signed),
            Err(GatewayIdentityError::Malformed)
        );
    }

    #[test]
    fn short_keys_are_refused() {
        assert!(GatewayIdentityKey::new(&[1; 31]).is_err());
    }
}
