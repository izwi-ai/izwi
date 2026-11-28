//! `/v1/media` through the router: a tenant reaches only its own uploads,
//! never another tenant's, a `/v1/files` artifact's bytes or a record's
//! audio; an admin reaches every key, as before.

use axum::http::{Method, StatusCode};
use izwi_core::audio::{AudioEncoder, AudioFormat};
use izwi_hooks::TenantScope;
use serde_json::{json, Value};

use crate::api::openai::files::tests::{bytes, json as read_json, TestServer};
use crate::saved_voice_store::{NewSavedVoice, NewVoiceConsent};
use crate::tenancy::RecordScope;
use crate::test_support::env_lock;

fn wav() -> Vec<u8> {
    let tone: Vec<f32> = (0..1_600)
        .map(|index| (index as f32 * 220.0 * std::f32::consts::TAU / 16_000.0).sin() * 0.3)
        .collect();
    AudioEncoder::new(16_000, 1)
        .encode(&tone, AudioFormat::Wav)
        .expect("wav")
}

fn base64(bytes: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// `POST /v1/media` of `bytes` from `tenant`; the upload's answer.
async fn upload(server: &TestServer, tenant: &str, bytes: &[u8], content_type: &str) -> Value {
    let response = server
        .post_json(
            "/v1/media",
            tenant,
            json!({
                "data_base64": base64(bytes),
                "content_type": content_type,
                "filename": "clip.bin",
                "namespace": "shared-name",
            }),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    read_json(response).await
}

/// The paths `tenant`'s `GET /v1/media` lists.
async fn listed(server: &TestServer, tenant: &str) -> Vec<String> {
    let response = server.call(Method::GET, "/v1/media", tenant).await;
    assert_eq!(response.status(), StatusCode::OK, "{tenant} lists");
    read_json(response).await["media"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["path"].as_str().unwrap().to_string())
        .collect()
}

/// `tenant`'s `method` on `/v1/media/{key}` answers the same `404` as a
/// key that names nothing.
async fn assert_out_of_reach(server: &TestServer, method: Method, tenant: &str, key: &str) {
    let answer = |key: String| {
        let method = method.clone();
        async move {
            let response = server
                .call(method.clone(), &format!("/v1/media/{key}"), tenant)
                .await;
            assert_eq!(
                response.status(),
                StatusCode::NOT_FOUND,
                "{method} {key} for {tenant}"
            );
            read_json(response).await
        }
    };
    assert_eq!(
        answer(key.to_string()).await,
        answer("generated/media/shared-name/missing.wav".to_string()).await,
        "{method} {key}: out of reach answers like a missing key"
    );
}

/// The paths the admin's `GET /v1/media` lists: a walk of the media root.
/// A test server's state does not keep its media root, which the list
/// resolves from the environment, so the walk runs with the server's root
/// set there.
async fn admin_root_listing(server: &TestServer) -> Vec<String> {
    let response = {
        let _guard = env_lock();
        std::env::set_var("IZWI_MEDIA_DIR", server.root.join("media"));
        let response = server.call(Method::GET, "/v1/media", "anonymous").await;
        std::env::remove_var("IZWI_MEDIA_DIR");
        response
    };
    assert_eq!(response.status(), StatusCode::OK);
    read_json(response).await["media"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["path"].as_str().unwrap().to_string())
        .collect()
}

async fn get_bytes(server: &TestServer, tenant: &str, key: &str) -> Vec<u8> {
    let response = server
        .call(Method::GET, &format!("/v1/media/{key}"), tenant)
        .await;
    assert_eq!(response.status(), StatusCode::OK, "GET {key} for {tenant}");
    bytes(response).await
}

/// Tenant b neither lists, reads nor deletes tenant a's uploads (audio, its
/// canonical copy, or opaque bytes), even in the same client-chosen
/// namespace; a lists and reads its own and deletes them for good; the
/// admin reaches them by key.
#[tokio::test]
async fn media_uploads_stay_with_their_tenant() {
    let server = TestServer::new("media-tenancy");
    let audio = upload(&server, "a", &wav(), "audio/wav").await;
    let opaque = upload(&server, "a", b"notes for a", "text/plain").await;
    let audio_path = audio["path"].as_str().unwrap().to_string();
    let canonical_path = audio["canonical_path"].as_str().unwrap().to_string();
    let opaque_path = opaque["path"].as_str().unwrap().to_string();
    assert!(
        opaque["media_asset_id"].as_str().is_some(),
        "an opaque upload is registered: {opaque}"
    );
    let a_paths = [&audio_path, &canonical_path, &opaque_path];

    // b's own upload lands in the same namespace.
    let b_upload = upload(&server, "b", b"notes for b", "text/plain").await;
    let b_path = b_upload["path"].as_str().unwrap().to_string();

    assert_eq!(listed(&server, "b").await, vec![b_path.clone()]);
    for key in a_paths {
        assert_out_of_reach(&server, Method::GET, "b", key).await;
        assert_out_of_reach(&server, Method::DELETE, "b", key).await;
    }

    // a's uploads are intact; a lists exactly its own, newest first.
    let mut a_listed = listed(&server, "a").await;
    a_listed.sort();
    let mut expected: Vec<String> = a_paths.iter().map(|path| path.to_string()).collect();
    expected.sort();
    assert_eq!(a_listed, expected);
    assert_eq!(get_bytes(&server, "a", &audio_path).await, wav());
    assert_eq!(get_bytes(&server, "a", &opaque_path).await, b"notes for a");
    assert!(!get_bytes(&server, "a", &canonical_path).await.is_empty());
    assert_out_of_reach(&server, Method::GET, "a", &b_path).await;

    // The admin reaches a's uploads by key.
    assert_eq!(
        get_bytes(&server, "anonymous", &opaque_path).await,
        b"notes for a"
    );

    // a's delete removes the object and its row: a no longer lists it.
    let response = server
        .call(Method::DELETE, &format!("/v1/media/{opaque_path}"), "a")
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(!listed(&server, "a").await.contains(&opaque_path));
    assert_out_of_reach(&server, Method::GET, "a", &opaque_path).await;
    assert!(server
        .state
        .batch_runtime_store
        .get_media_asset_by_storage_key(&opaque_path, &RecordScope::All)
        .await
        .unwrap()
        .is_none());
    let response = server
        .call(
            Method::GET,
            &format!("/v1/media/{opaque_path}"),
            "anonymous",
        )
        .await;
    assert_eq!(
        response.status(),
        StatusCode::NOT_FOUND,
        "the object is gone"
    );
}

/// Pitfall P1/P2: `/v1/media` keys are not a way around `/v1/files` or a
/// saved voice's routes. No tenant but an admin reads or deletes a file's
/// stored bytes, a voice's clip or a consent recording through it, not even
/// their owner: those have their own scoped routes.
#[tokio::test]
async fn record_and_artifact_keys_are_not_reachable_through_media() {
    let server = TestServer::new("media-record-keys");
    let file_id = server
        .upload_ok("a", "user_data", "data.jsonl", b"{\"secret\":1}\n")
        .await;
    let artifact_id = uuid::Uuid::parse_str(file_id.strip_prefix("file-").unwrap())
        .unwrap()
        .to_string();
    let file_key = server
        .state
        .batch_runtime_store
        .get_media_asset(&artifact_id)
        .await
        .unwrap()
        .expect("the file's stored object")
        .storage_key;
    assert!(
        file_key.starts_with("generated/reserved-writes/"),
        "{file_key}"
    );

    let owner = TenantScope::for_tenant("a");
    let voice = server
        .state
        .saved_voice_store
        .create_voice(
            NewSavedVoice {
                name: "Narrator".to_string(),
                consent_id: None,
                permission_provenance: None,
                reference_text: Some("Hello there.".to_string()),
                reference_language: None,
                audio_mime_type: "audio/wav".to_string(),
                audio_filename: None,
                audio_bytes: wav(),
                source_route_kind: None,
                source_record_id: None,
                shared: false,
            },
            &owner,
        )
        .await
        .expect("voice");
    let voice_key = server
        .state
        .saved_voice_store
        .get_audio(voice.id.clone(), &RecordScope::All)
        .await
        .unwrap()
        .expect("voice audio")
        .audio_storage_path;
    let consent = server
        .state
        .saved_voice_store
        .create_consent(
            NewVoiceConsent {
                name: "Narrator".to_string(),
                language: "en".to_string(),
                recording_bytes: wav(),
                recording_mime_type: "audio/wav".to_string(),
                recording_filename: None,
            },
            &owner,
        )
        .await
        .expect("consent");

    for key in [&file_key, &voice_key, &consent.recording_storage_path] {
        for tenant in ["b", "a"] {
            assert_out_of_reach(&server, Method::GET, tenant, key).await;
            assert_out_of_reach(&server, Method::DELETE, tenant, key).await;
        }
        assert!(!listed(&server, "b").await.contains(key));
        assert!(!listed(&server, "a").await.contains(key));
        // The admin still reaches every key.
        get_bytes(&server, "anonymous", key).await;
    }

    // The file and the voice are intact for their owner.
    assert_eq!(server.content("a", &file_id).await, b"{\"secret\":1}\n");
    let response = server
        .call(Method::GET, &format!("/v1/voices/{}/audio", voice.id), "a")
        .await;
    assert_eq!(response.status(), StatusCode::OK);
}

/// A single-user install (every caller the local anonymous principal, the
/// admin) keeps today's `/v1/media`: the list walks the media root, so it
/// shows objects that have no media row (as an older install's), and any
/// key reads and deletes.
#[tokio::test]
async fn anonymous_keeps_the_media_root_as_before() {
    let server = TestServer::new("media-noop");
    let uploaded = upload(&server, "anonymous", b"mine", "text/plain").await;
    let uploaded_path = uploaded["path"].as_str().unwrap().to_string();
    let legacy_path = "generated/media/api/legacy.txt";
    let legacy_file = server.root.join("media").join(legacy_path);
    std::fs::create_dir_all(legacy_file.parent().unwrap()).unwrap();
    std::fs::write(&legacy_file, b"from before").unwrap();

    let paths = admin_root_listing(&server).await;
    assert!(paths.contains(&uploaded_path), "{paths:?}");
    assert!(paths.contains(&legacy_path.to_string()), "{paths:?}");
    assert_eq!(
        get_bytes(&server, "anonymous", &uploaded_path).await,
        b"mine"
    );
    assert_eq!(
        get_bytes(&server, "anonymous", legacy_path).await,
        b"from before"
    );

    for key in [uploaded_path.as_str(), legacy_path] {
        let response = server
            .call(Method::DELETE, &format!("/v1/media/{key}"), "anonymous")
            .await;
        assert_eq!(response.status(), StatusCode::OK, "{key}");
        let response = server
            .call(Method::GET, &format!("/v1/media/{key}"), "anonymous")
            .await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{key}");
    }
    assert!(!legacy_file.exists());
}
