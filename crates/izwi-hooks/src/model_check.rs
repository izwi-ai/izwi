//! The metadata of the model check: `PolicyEngine::authorize` with
//! [`EnterpriseAction::InferenceModel`](crate::EnterpriseAction::InferenceModel).
//!
//! Every value is a string. A key that does not apply (a voice on a chat
//! request) is absent. An implementation must ignore keys and values it
//! does not know: the contract only grows.

/// The route template the inference came in on (`/v1/audio/speech`);
/// absent for work no request is waiting on (a `/v1/batches` line).
pub const ROUTE: &str = "route";
/// What kind of inference this is: one of
/// [`usage_keys::route_class`](crate::usage_keys::route_class), as on the
/// quota request and the usage commit.
pub const ROUTE_CLASS: &str = crate::usage_keys::ROUTE_CLASS;
/// Speech: how the request names the voice it speaks with, one of
/// [`voice_kind`].
pub const VOICE_KIND: &str = "voice_kind";
/// Speech: the voice, when it has an id: a saved voice's id, or a model
/// speaker's name.
pub const VOICE_ID: &str = "voice_id";

/// Values of [`VOICE_KIND`].
pub mod voice_kind {
    /// A speaker the model ships with, by name (`voice_id`). On a model
    /// that only clones, a name may stand for an uploaded voice.
    pub const BUILT_IN: &str = "built_in";
    /// A saved voice, by its id (`voice_id`).
    pub const SAVED: &str = "saved";
    /// Reference audio sent with the request (a clone of a voice the
    /// server has not stored); no `voice_id`.
    pub const REFERENCE: &str = "reference";
    /// A voice described in words (`instructions`); no `voice_id`.
    pub const DESIGNED: &str = "designed";
    /// The model's own default voice; no `voice_id`.
    pub const DEFAULT: &str = "default";
}
