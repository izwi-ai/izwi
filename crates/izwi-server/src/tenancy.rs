//! Which tenant's stored records a request may reach.
//!
//! Every first-party record carries the [`TenantScope`] of the tenant that
//! owns it. A caller lists and creates records in its own scope; it reads,
//! changes and deletes by id only its own records, unless it is an admin
//! ([`RequestContext::is_admin`]), who reaches every tenant's. A record
//! outside the caller's reach answers `404`, like one that does not exist.

use izwi_hooks::TenantScope;
use sea_orm::Value;

use axum::response::{IntoResponse, Response};
use axum::Json;

use crate::api::request_context::RequestContext;
use crate::error::ApiError;
use crate::state::AppState;

/// The records a store call may touch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordScope {
    /// One tenant's records.
    Tenant(TenantScope),
    /// Every tenant's records: an admin's by-id access, and work the server
    /// does for every tenant (startup recovery, retention).
    All,
}

impl RecordScope {
    /// The caller's own records: what it lists and what it creates.
    pub fn own(ctx: &RequestContext) -> Self {
        Self::Tenant(ctx.tenant_scope())
    }

    /// The records the caller may read, change or delete by id: its own,
    /// or every tenant's for an admin.
    pub fn reachable(ctx: &RequestContext) -> Self {
        if ctx.is_admin() {
            Self::All
        } else {
            Self::own(ctx)
        }
    }

    /// The local anonymous principal's records (a single-user install's).
    pub fn anonymous() -> Self {
        Self::Tenant(TenantScope::anonymous())
    }

    /// Whether a record stored under `scope` is in reach.
    pub fn admits(&self, scope: &str) -> bool {
        match self {
            Self::Tenant(own) => own.as_str() == scope,
            Self::All => true,
        }
    }

    /// The one tenant this names, if it names one.
    pub fn tenant(&self) -> Option<&TenantScope> {
        match self {
            Self::Tenant(scope) => Some(scope),
            Self::All => None,
        }
    }

    /// The SQL condition that keeps a query in reach, as `?{placeholder}`
    /// on `column`, with its value; `None` when every tenant is in reach.
    pub fn condition(&self, column: &str, placeholder: usize) -> Option<(String, Value)> {
        self.tenant().map(|scope| {
            (
                format!("{column} = ?{placeholder}"),
                scope.as_str().to_string().into(),
            )
        })
    }

    /// [`Self::condition`] as an `AND …` suffix, empty when every tenant is
    /// in reach; pushes the value onto `values`.
    pub fn and_condition(&self, column: &str, values: &mut Vec<Value>) -> String {
        match self.condition(column, values.len() + 1) {
            Some((condition, value)) => {
                values.push(value);
                format!(" AND {condition}")
            }
            None => String::new(),
        }
    }
}

/// The scope a new record of the caller's is stored under.
pub fn owner(ctx: &RequestContext) -> TenantScope {
    ctx.tenant_scope()
}

/// The `tenant_scope` query parameter of a first-party list: a scope, or
/// `*` for every tenant's records. Admins only.
#[derive(Debug, Default, serde::Deserialize)]
pub struct TenantScopeFilter {
    #[serde(default)]
    pub tenant_scope: Option<String>,
}

/// Which records a list shows, and whether its items say whose they are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListScope {
    pub scope: RecordScope,
    /// An admin passed the filter: each item carries its `tenant_scope`.
    pub annotate: bool,
}

/// A list shows the caller's own records. An admin may name another
/// scope, or `*` for every tenant's, and then each item carries its
/// `tenant_scope`; anyone else naming a scope but its own gets `403`.
pub fn list_scope(ctx: &RequestContext, requested: Option<&str>) -> Result<ListScope, ApiError> {
    let own = ListScope {
        scope: RecordScope::own(ctx),
        annotate: false,
    };
    let Some(requested) = requested.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(own);
    };
    if !ctx.is_admin() {
        return if requested == ctx.tenant_scope().as_str() {
            Ok(own)
        } else {
            Err(ApiError::forbidden(
                "Only an admin can list another tenant's records.",
            ))
        };
    }
    let scope = if requested == "*" {
        RecordScope::All
    } else {
        RecordScope::Tenant(TenantScope::parse(requested).ok_or_else(|| {
            ApiError::invalid_param(
                "tenant_scope",
                "A tenant scope is `*`, `anonymous` or a 64-character lowercase hex digest.",
            )
        })?)
    };
    Ok(ListScope {
        scope,
        annotate: true,
    })
}

/// A list response: `body` as it is, or, when the list names whose its
/// items are, with each item of its `field` array (the body itself for
/// `""`) carrying the `tenant_scope` its row in one of `tables` has.
pub async fn list_response<T: serde::Serialize>(
    state: &AppState,
    listing: &ListScope,
    tables: &[&str],
    field: &str,
    body: T,
) -> Result<Response, ApiError> {
    if !listing.annotate {
        return Ok(Json(body).into_response());
    }
    let mut value = serde_json::to_value(body)
        .map_err(|err| ApiError::internal(format!("Failed to encode the list: {err}")))?;
    let items = if field.is_empty() {
        Some(&mut value)
    } else {
        value.get_mut(field)
    };
    if let Some(serde_json::Value::Array(items)) = items {
        let ids = items
            .iter()
            .filter_map(|item| Some(item.get("id")?.as_str()?.to_string()))
            .collect::<Vec<_>>();
        let scopes = state
            .batch_runtime_store
            .tenant_scopes_of(tables, &ids)
            .await
            .map_err(|err| crate::error::store_api_error(err, "Failed to read record scopes"))?;
        for item in items.iter_mut() {
            let scope = item
                .get("id")
                .and_then(serde_json::Value::as_str)
                .and_then(|id| scopes.get(id))
                .cloned();
            if let (Some(scope), Some(item)) = (scope, item.as_object_mut()) {
                item.insert("tenant_scope".to_string(), scope.into());
            }
        }
    }
    Ok(Json(value).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use izwi_hooks::Principal;

    fn tenant(id: &str) -> Principal {
        Principal {
            id: format!("{id}-user"),
            display_name: None,
            tenant_id: Some(id.to_string()),
            roles: vec!["inference".to_string()],
            attributes: Default::default(),
        }
    }

    #[test]
    fn a_tenant_reaches_its_own_records_and_an_admin_every_tenants() {
        let ctx = RequestContext::new("c".into(), tenant("acme"));
        let own = RecordScope::own(&ctx);
        assert_eq!(RecordScope::reachable(&ctx), own);
        assert!(own.admits(TenantScope::for_tenant("acme").as_str()));
        assert!(!own.admits(TenantScope::for_tenant("globex").as_str()));
        assert!(!own.admits("anonymous"));

        let admin = RequestContext::new("c".into(), tenant("acme")).with_admin(true);
        assert_eq!(RecordScope::own(&admin), own, "an admin lists its own");
        assert_eq!(RecordScope::reachable(&admin), RecordScope::All);
        assert!(RecordScope::All.admits("anonymous"));
    }

    #[test]
    fn conditions_bind_the_scope_after_the_other_values() {
        let scope = RecordScope::Tenant(TenantScope::for_tenant("acme"));
        let mut values: Vec<Value> = vec![1i64.into()];
        assert_eq!(
            scope.and_condition("tenant_scope", &mut values),
            " AND tenant_scope = ?2"
        );
        assert_eq!(values.len(), 2);
        assert_eq!(
            RecordScope::All.and_condition("tenant_scope", &mut values),
            ""
        );
        assert_eq!(values.len(), 2);
    }
}
