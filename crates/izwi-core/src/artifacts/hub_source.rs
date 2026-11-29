//! Where model files are downloaded from: Hugging Face, or a mirror that
//! serves the same paths (`IZWI_HF_ENDPOINT`), with an optional access token
//! (`IZWI_HF_TOKEN`).

use crate::error::{Error, Result};

/// The Hub endpoint used when `IZWI_HF_ENDPOINT` is unset, and the origin
/// the catalog's pinned Hub URLs are written against.
pub const DEFAULT_HUB_ENDPOINT: &str = "https://huggingface.co";

/// A Hub endpoint and the token sent to it.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct HubSource {
    endpoint: String,
    token: Option<String>,
}

impl std::fmt::Debug for HubSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HubSource")
            .field("endpoint", &self.endpoint)
            .field("token", &self.token.as_ref().map(|_| "<set>"))
            .finish()
    }
}

impl HubSource {
    /// `IZWI_HF_ENDPOINT` and `IZWI_HF_TOKEN`, or Hugging Face without a
    /// token.
    pub(crate) fn from_env() -> Result<Self> {
        let endpoint = crate::env::value("IZWI_HF_ENDPOINT");
        let token = crate::env::value("IZWI_HF_TOKEN");
        Self::new(endpoint.as_deref().unwrap_or(DEFAULT_HUB_ENDPOINT), token)
            .map_err(|error| Error::ConfigError(format!("IZWI_HF_ENDPOINT: {error}")))
    }

    pub(crate) fn new(endpoint: &str, token: Option<String>) -> std::result::Result<Self, String> {
        let token = token
            .map(|token| token.trim().to_string())
            .filter(|token| !token.is_empty());
        Ok(Self {
            endpoint: normalize_endpoint(endpoint)?,
            token,
        })
    }

    /// The same source pointed at `endpoint` (an enterprise policy's
    /// `source_override`). The token was issued for the configured endpoint
    /// and is not sent to another one.
    pub(crate) fn with_endpoint(&self, endpoint: &str) -> Result<Self> {
        let endpoint = normalize_endpoint(endpoint)
            .map_err(|error| Error::ConfigError(format!("model source override: {error}")))?;
        let token = (endpoint == self.endpoint)
            .then(|| self.token.clone())
            .flatten();
        Ok(Self { endpoint, token })
    }

    pub(crate) fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// `url` as this endpoint serves it: a URL written against Hugging Face
    /// moves to the endpoint, any other URL (a file pinned on GitHub) stays.
    pub(crate) fn resolve(&self, url: &str) -> String {
        match under(url, DEFAULT_HUB_ENDPOINT) {
            Some(path) => format!("{}{path}", self.endpoint),
            None => url.to_string(),
        }
    }

    /// Add the token to a request for `url`, when `url` is on this endpoint.
    /// reqwest drops the header again if the endpoint redirects to another
    /// host (the Hub's CDN).
    pub(crate) fn authorize(
        &self,
        request: reqwest::RequestBuilder,
        url: &str,
    ) -> reqwest::RequestBuilder {
        match &self.token {
            Some(token) if under(url, &self.endpoint).is_some() => request.bearer_auth(token),
            _ => request,
        }
    }
}

/// The path of `url` below `endpoint`, when `url` is on it.
fn under<'a>(url: &'a str, endpoint: &str) -> Option<&'a str> {
    url.strip_prefix(endpoint)
        .filter(|path| path.is_empty() || path.starts_with('/'))
}

/// An `http(s)` origin, optionally with a path prefix, without a trailing
/// slash. Credentials belong in the token and a query cannot be a prefix.
fn normalize_endpoint(endpoint: &str) -> std::result::Result<String, String> {
    let endpoint = endpoint.trim().trim_end_matches('/');
    let url = reqwest::Url::parse(endpoint)
        .map_err(|_| "expected a URL such as https://hub.example.com".to_string())?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return Err("expected an http or https URL".to_string());
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("the URL must not carry credentials; use IZWI_HF_TOKEN".to_string());
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err("the URL must not have a query or a fragment".to_string());
    }
    Ok(endpoint.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_endpoint_leaves_every_url_alone() {
        let hub = HubSource::new(DEFAULT_HUB_ENDPOINT, None).unwrap();
        assert_eq!(hub.endpoint(), "https://huggingface.co");
        for url in [
            "https://huggingface.co/kyutai/mimi/resolve/abc/config.json",
            "https://raw.githubusercontent.com/resemble-ai/Perth/abc/x.tar",
        ] {
            assert_eq!(hub.resolve(url), url);
        }
    }

    #[test]
    fn a_mirror_serves_hub_urls_and_leaves_other_hosts_alone() {
        let hub = HubSource::new(" https://mirror.example.com/hf/ ", None).unwrap();
        assert_eq!(hub.endpoint(), "https://mirror.example.com/hf");
        assert_eq!(
            hub.resolve("https://huggingface.co/kyutai/mimi/resolve/abc/config.json"),
            "https://mirror.example.com/hf/kyutai/mimi/resolve/abc/config.json"
        );
        assert_eq!(
            hub.resolve("https://raw.githubusercontent.com/resemble-ai/Perth/abc/x.tar"),
            "https://raw.githubusercontent.com/resemble-ai/Perth/abc/x.tar"
        );
        // A host that merely starts with the Hub's name is another host.
        assert_eq!(
            hub.resolve("https://huggingface.co.evil.example/x"),
            "https://huggingface.co.evil.example/x"
        );
    }

    #[test]
    fn endpoints_are_validated() {
        for bad in [
            "",
            "mirror.example.com",
            "ftp://mirror.example.com",
            "https://user:secret@mirror.example.com",
            "https://mirror.example.com/?token=1",
            "https://mirror.example.com/#frag",
        ] {
            assert!(HubSource::new(bad, None).is_err(), "{bad:?}");
        }
        assert!(HubSource::new("http://10.0.0.5:8080", None).is_ok());
    }

    fn authorization(hub: &HubSource, url: &str) -> Option<String> {
        let request = hub
            .authorize(reqwest::Client::new().get(url), url)
            .build()
            .unwrap();
        request
            .headers()
            .get(reqwest::header::AUTHORIZATION)
            .map(|value| value.to_str().unwrap().to_string())
    }

    #[test]
    fn the_token_goes_to_the_configured_endpoint_only() {
        let _ = rustls::crypto::ring::default_provider().install_default();
        let hub = HubSource::new("https://mirror.example.com", Some(" hf_secret ".into())).unwrap();
        assert_eq!(
            authorization(
                &hub,
                "https://mirror.example.com/org/model/resolve/main/a.bin"
            )
            .as_deref(),
            Some("Bearer hf_secret")
        );
        for elsewhere in [
            "https://raw.githubusercontent.com/org/repo/abc/file",
            "https://mirror.example.com.evil.example/org/model",
        ] {
            assert_eq!(authorization(&hub, elsewhere), None, "{elsewhere}");
        }

        // A policy's source override is another endpoint: no token.
        let overridden = hub.with_endpoint("https://bundles.internal/hf").unwrap();
        assert_eq!(overridden.endpoint(), "https://bundles.internal/hf");
        assert_eq!(
            authorization(&overridden, "https://bundles.internal/hf/org/model"),
            None
        );
        // Naming the configured endpoint keeps it.
        let same = hub.with_endpoint("https://mirror.example.com/").unwrap();
        assert_eq!(same, hub);
        assert!(hub.with_endpoint("not a url").is_err());

        assert!(!format!("{hub:?}").contains("hf_secret"));
        assert_eq!(
            HubSource::new(DEFAULT_HUB_ENDPOINT, Some("  ".into()))
                .unwrap()
                .token,
            None
        );
    }
}
