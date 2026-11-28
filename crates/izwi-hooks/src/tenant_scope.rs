//! The namespace a caller's stored records live in.
//!
//! Every durable store keys a record by one string, the caller's
//! [`TenantScope`]: `anonymous` for the local anonymous principal, otherwise
//! the lowercase hex SHA-256 of the principal's namespace (`tenant:<id>`, or
//! `principal:<id>` for a principal with no tenant). Files, batches, artifacts
//! and jobs already store this form, so every store shares it, and a hook
//! implementation can compute the scope of one of its tenants with
//! [`TenantScope::for_tenant`] instead of copying the rule.

use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::Principal;

/// The scope of the local anonymous principal, and of every record stored
/// before records had a scope.
pub const ANONYMOUS_TENANT_SCOPE: &str = "anonymous";

/// A caller's record namespace: `anonymous`, or 64 lowercase hex digits.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct TenantScope(String);

impl TenantScope {
    /// The local anonymous principal's scope.
    pub fn anonymous() -> Self {
        Self(ANONYMOUS_TENANT_SCOPE.to_string())
    }

    pub fn is_anonymous(&self) -> bool {
        self.0 == ANONYMOUS_TENANT_SCOPE
    }

    /// The scope of a scheduling key (`None` is the local anonymous
    /// principal), the digest the gateway and the quotas already use.
    pub fn from_key(key: Option<[u8; 32]>) -> Self {
        match key {
            Some(key) => Self(hex::encode(key)),
            None => Self::anonymous(),
        }
    }

    /// The scope of `principal`'s records.
    pub fn for_principal(principal: &Principal) -> Self {
        if principal.is_local_anonymous() {
            return Self::anonymous();
        }
        Self::for_namespace(&principal.namespace())
    }

    /// The scope of the records of tenant `tenant_id`, as any principal the
    /// auth hook gives that tenant sees them.
    pub fn for_tenant(tenant_id: &str) -> Self {
        Self::for_namespace(&format!("tenant:{tenant_id}"))
    }

    /// The scope of a principal namespace (`tenant:<id>` or `principal:<id>`).
    pub fn for_namespace(namespace: &str) -> Self {
        Self(hex::encode(Sha256::digest(namespace.as_bytes())))
    }

    /// The scope an izwi-server gave a gateway tenant before it trusted a
    /// signed gateway identity: it nested the tenant's scope under its own
    /// upstream principal's namespace (`inner_namespace`), so those records
    /// sit apart from the tenant's scope until an operator reassigns them.
    pub fn legacy_gateway_scope(inner_namespace: &str, scope: &TenantScope) -> Self {
        Self::for_namespace(&format!("tenant:{inner_namespace}/gateway:{}", scope.0))
    }

    /// A scope as stored or as an operator names it: `anonymous` or 64
    /// lowercase hex digits.
    pub fn parse(value: &str) -> Option<Self> {
        let valid = value == ANONYMOUS_TENANT_SCOPE
            || (value.len() == 64
                && value
                    .bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')));
        valid.then(|| Self(value.to_string()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The scheduling key this scope names; `None` for `anonymous`.
    pub fn key(&self) -> Option<[u8; 32]> {
        let mut key = [0u8; 32];
        hex::decode_to_slice(&self.0, &mut key).ok().map(|()| key)
    }
}

impl fmt::Display for TenantScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl TryFrom<String> for TenantScope {
    type Error = String;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value).ok_or_else(|| format!("invalid tenant scope `{value}`"))
    }
}

impl From<TenantScope> for String {
    fn from(scope: TenantScope) -> Self {
        scope.0
    }
}

impl AsRef<str> for TenantScope {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tenant(id: &str, tenant: Option<&str>) -> Principal {
        Principal {
            id: id.to_string(),
            display_name: None,
            tenant_id: tenant.map(str::to_string),
            roles: vec!["inference".to_string()],
            attributes: Default::default(),
        }
    }

    #[test]
    fn the_local_anonymous_principal_has_the_anonymous_scope() {
        let scope = TenantScope::for_principal(&Principal::local_anonymous());
        assert!(scope.is_anonymous());
        assert_eq!(scope.as_str(), "anonymous");
        assert_eq!(scope.key(), None);
        assert_eq!(TenantScope::from_key(None), scope);
    }

    #[test]
    fn every_principal_of_a_tenant_shares_its_scope() {
        let first = TenantScope::for_principal(&tenant("key-1", Some("acme")));
        let second = TenantScope::for_principal(&tenant("key-2", Some("acme")));
        assert_eq!(first, second);
        assert_eq!(first, TenantScope::for_tenant("acme"));
        assert_ne!(first, TenantScope::for_tenant("globex"));
        assert_eq!(TenantScope::from_key(first.key()), first);
    }

    #[test]
    fn a_principal_without_a_tenant_is_its_own_scope() {
        let keyed = TenantScope::for_principal(&tenant("ops", None));
        assert_eq!(keyed, TenantScope::for_namespace("principal:ops"));
        assert_ne!(keyed, TenantScope::for_tenant("ops"));
    }

    #[test]
    fn only_the_stored_forms_parse() {
        let scope = TenantScope::for_tenant("acme");
        assert_eq!(TenantScope::parse(scope.as_str()), Some(scope.clone()));
        assert_eq!(
            TenantScope::parse("anonymous"),
            Some(TenantScope::anonymous())
        );
        for bad in [
            "",
            "tenant:acme",
            "principal:local-anonymous",
            &scope.as_str().to_uppercase(),
            &scope.as_str()[..63],
        ] {
            assert_eq!(TenantScope::parse(bad), None, "{bad}");
        }
        let json = serde_json::to_string(&scope).unwrap();
        assert_eq!(serde_json::from_str::<TenantScope>(&json).unwrap(), scope);
        assert!(serde_json::from_str::<TenantScope>("\"tenant:acme\"").is_err());
    }

    #[test]
    fn a_legacy_gateway_scope_nests_the_tenant_under_the_upstream() {
        let scope = TenantScope::for_tenant("acme");
        let legacy = TenantScope::legacy_gateway_scope("principal:local-anonymous", &scope);
        assert_eq!(
            legacy,
            TenantScope::for_namespace(&format!(
                "tenant:principal:local-anonymous/gateway:{}",
                scope.as_str()
            ))
        );
    }
}
