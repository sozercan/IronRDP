use core::time::Duration;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use ironrdp_client::config::{ClipboardType, ConfigBuilder, Destination, TransportKind};
use ironrdp_client::entra::{
    __test_rsa_jwk_thumbprint, __test_validate_token_response, EntraAuthSession, EntraAuthorization, EntraPopKey,
    RdpResource,
};
use ironrdp_client::output_channel::output_channel;
use ironrdp_client::rdp::{RdpClient, RdpOutputEvent};
use ironrdp_core::{decode, encode_vec};
use ironrdp_pdu::nego::{ConnectionConfirm, ConnectionRequest, ResponseFlags, SecurityProtocol};
use ironrdp_pdu::rdp::capability_sets::MajorPlatformType;
use ironrdp_pdu::rdp::server_redirection::{ServerRedirectionPdu, TargetCertificateContainer};
use ironrdp_pdu::x224::X224;
use picky::jose::jwk::Jwk;
use picky::jose::jws::{Jws, JwsAlg};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use url::Url;

// oracle: spec MS-RDPBCGR §2.2.18.2.1; spec MS-RDPBCGR §4.11.4; spec RFC 3986 §3.3
#[test]
fn builds_host_and_device_resource_uris_as_single_path_segments() {
    assert_eq!(
        RdpResource::HostName("desktop.example.com".to_owned())
            .uri()
            .expect("valid host resource"),
        "ms-device-service://termsrv.wvd.microsoft.com/name/desktop.example.com/user_impersonation"
    );
    assert_eq!(
        RdpResource::DeviceId("device/id".to_owned())
            .uri()
            .expect("device ID is escaped as a path segment"),
        "ms-device-service://termsrv.wvd.microsoft.com/id/device%2Fid/user_impersonation"
    );
    assert!(RdpResource::HostName(String::new()).uri().is_err());
}

// oracle: spec RFC 7638 §3.1
#[test]
fn rsa_jwk_thumbprint_matches_rfc7638_vector() {
    let rfc7638_jwk = r#"{
        "kty": "RSA",
        "n": "0vx7agoebGcQSuuPiLJXZptN9nndrQmbXEps2aiAFbWhM78LhWx4cbbfAAtVT86zwu1RK7aPFFxuhDR1L6tSoc_BJECPebWKRXjBZCiFV4n3oknjhMstn64tZ_2W-5JsGY4Hc5n9yBXArwl93lqt7_RN5w6Cf0h4QyQ5v-65YGjQR0_FDW2QvzqY368QQMicAtaSqzs8KJZgnYb9c7d0zgdAZHzu6qMQvRL5hajrn1n91CbOpbISD08qNLyrdkt-bFTWhAI4vMQFh6WeZu0fM4lFd2NcRwr3XPksINHaQ-G_xBniIqbw0Ls1jF44-csFCur-kEgU8awapJzKnqDKgw",
        "e": "AQAB",
        "alg": "RS256",
        "use": "sig",
        "kid": "2011-04-29"
    }"#;
    assert_eq!(
        __test_rsa_jwk_thumbprint(rfc7638_jwk).expect("compute RFC 7638 thumbprint"),
        "NzbLsXh8uDCcd-6MNwXF4W_7noWXFZAfHkxZsRGC9Xs"
    );
}

// oracle: spec MS-RDPBCGR §2.2.18.2.1; spec MS-RDPBCGR §4.11.4
#[tokio::test]
async fn signs_rdp_assertion_with_required_claims_and_rsa_key_id() {
    let key = EntraPopKey::generate().expect("generate PoP key");
    let expected_req_cnf = key.req_cnf().expect("encode req_cnf");
    let auth = EntraAuthSession::from_pop_token(
        "pop-access-token".to_owned(),
        Duration::from_secs(60),
        key,
        "ms-device-service://termsrv.wvd.microsoft.com/name/desktop.example.com/user_impersonation".to_owned(),
        Some("00000000-0000-0000-0000-000000000000"),
    )
    .expect("construct session from PoP token");
    assert!(!auth.is_expired());
    let before = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("current time")
        .as_secs();
    let assertion = auth
        .assertion("server-nonce", "aad-nonce")
        .await
        .expect("sign assertion");
    let after = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("current time")
        .as_secs();

    let payload_segment = assertion
        .as_str()
        .split('.')
        .nth(1)
        .expect("compact JWS payload segment");
    let payload_bytes = base64::Engine::decode(&base64::engine::general_purpose::URL_SAFE_NO_PAD, payload_segment)
        .expect("decode Base64URL payload");
    let unverified_claims: serde_json::Value = serde_json::from_slice(&payload_bytes).expect("decode assertion JSON");
    let jwk: Jwk = serde_json::from_value(unverified_claims["cnf"]["jwk"].clone()).expect("decode cnf.jwk");
    let public_key = jwk.to_public_key().expect("derive public key from cnf.jwk");

    let verified = Jws::decode(assertion.as_str(), &public_key).expect("verify assertion signature");
    assert_eq!(verified.header.alg, JwsAlg::RS256);
    assert_eq!(verified.header.kid.as_deref(), Some(expected_req_cnf.as_str()));

    let claims: serde_json::Value = serde_json::from_slice(&verified.payload).expect("decode assertion claims");
    let timestamp = claims["ts"].as_str().expect("timestamp is a JSON string");
    assert!(timestamp.bytes().all(|byte| byte.is_ascii_digit()));
    let timestamp: u64 = timestamp.parse().expect("timestamp contains whole Unix seconds");
    assert!(before <= timestamp && timestamp <= after);
    let client_claims: serde_json::Value = serde_json::from_str(
        claims["client_claims"]
            .as_str()
            .expect("client_claims is a JSON string"),
    )
    .expect("decode client claims");
    assert_eq!(claims["at"], "pop-access-token");
    assert_eq!(claims["nonce"], "server-nonce");
    assert_eq!(client_claims["aad_nonce"], "aad-nonce");
    assert_eq!(claims["cnf"]["jwk"]["kty"], "RSA");
    assert_eq!(claims["cnf"]["jwk"]["alg"], "RS256");
    assert_eq!(
        claims["u"],
        "ms-device-service://termsrv.wvd.microsoft.com/name/desktop.example.com/user_impersonation"
    );

    assert!(
        EntraAuthSession::from_pop_token(
            String::new(),
            Duration::from_secs(60),
            EntraPopKey::generate().expect("generate PoP key"),
            "ms-device-service://termsrv.wvd.microsoft.com/name/desktop.example.com/user_impersonation".to_owned(),
            None,
        )
        .is_err()
    );
    assert!(
        EntraAuthSession::from_pop_token(
            "pop-access-token".to_owned(),
            Duration::ZERO,
            EntraPopKey::generate().expect("generate PoP key"),
            "ms-device-service://termsrv.wvd.microsoft.com/name/desktop.example.com/user_impersonation".to_owned(),
            None,
        )
        .is_err()
    );
    assert!(
        EntraAuthSession::from_pop_token(
            "pop-access-token".to_owned(),
            Duration::from_secs(60),
            EntraPopKey::generate().expect("generate PoP key"),
            "ms-device-service://termsrv.wvd.microsoft.com/name/desktop.example.com/user_impersonation".to_owned(),
            Some("tenant/../../other"),
        )
        .is_err()
    );
}

// oracle: spec RFC 6749 §3.3; spec RFC 6749 §5.1; spec MS-RDPBCGR §4.11.4
#[test]
fn token_response_accepts_space_delimited_scope_list_and_rejects_mismatched_scope() {
    let resource_uri = "ms-device-service://termsrv.wvd.microsoft.com/name/desktop.example.com/user_impersonation";
    let multi_scope = serde_json::json!({
        "access_token": "pop-access-token",
        "token_type": "PoP",
        "expires_in": 3600,
        "scope": format!("openid profile {resource_uri}"),
    });
    assert_eq!(
        __test_validate_token_response(&multi_scope.to_string(), resource_uri).expect("accept multi-token scope"),
        Duration::from_secs(3600)
    );

    let wrong_scope = serde_json::json!({
        "access_token": "pop-access-token",
        "token_type": "PoP",
        "expires_in": 3600,
        "scope": "openid profile ms-device-service://termsrv.wvd.microsoft.com/name/other.example.com/user_impersonation",
    });
    assert!(__test_validate_token_response(&wrong_scope.to_string(), resource_uri).is_err());

    let expired = serde_json::json!({
        "access_token": "pop-access-token",
        "token_type": "PoP",
        "expires_in": 0,
        "scope": resource_uri,
    });
    assert!(__test_validate_token_response(&expired.to_string(), resource_uri).is_err());
}

// oracle: spec RFC 6749 §4.1.1; spec RFC 7636 §4.3; spec MS-RDPBCGR §4.11.4
#[tokio::test]
async fn authorization_request_uses_scope_state_and_pkce() {
    let request = EntraAuthorization::begin(
        "8aa28d12-42ad-4ae8-8ed5-f8a593d77f63",
        Url::parse("https://client.example.com/signin-callback").expect("valid application redirect"),
        RdpResource::HostName("desktop.example.com".to_owned()),
    )
    .await
    .expect("create authorization request");
    let query = request
        .authorization_url()
        .query_pairs()
        .into_owned()
        .collect::<std::collections::HashMap<_, _>>();
    assert_eq!(
        query.get("client_id").map(String::as_str),
        Some("8aa28d12-42ad-4ae8-8ed5-f8a593d77f63")
    );
    assert_eq!(
        query.get("redirect_uri").map(String::as_str),
        Some("https://client.example.com/signin-callback")
    );
    assert_eq!(query.get("response_type").map(String::as_str), Some("code"));
    assert_eq!(query.get("response_mode").map(String::as_str), Some("form_post"));
    assert_eq!(query.get("code_challenge_method").map(String::as_str), Some("S256"));
    assert_eq!(
        query.get("scope").map(String::as_str),
        Some("ms-device-service://termsrv.wvd.microsoft.com/name/desktop.example.com/user_impersonation")
    );
    assert_eq!(query.get("state").map(String::as_str), Some(request.state()));
    assert!(query.get("code_challenge").is_some_and(|value| !value.is_empty()));
}

// oracle: spec RFC 6749 §4.1.1
#[tokio::test]
async fn authorization_requires_explicit_client_id() {
    let result = EntraAuthorization::begin(
        "",
        Url::parse("https://client.example.com/signin-callback").expect("valid application redirect"),
        RdpResource::HostName("desktop.example.com".to_owned()),
    )
    .await;
    assert!(result.is_err(), "missing client ID must not use a first-party default");
}

// oracle: spec RFC 6749 §3.1.2
#[tokio::test]
async fn authorization_rejects_redirect_fragment() {
    let result = EntraAuthorization::begin(
        "8aa28d12-42ad-4ae8-8ed5-f8a593d77f63",
        Url::parse("https://client.example.com/signin-callback#fragment").expect("valid URL"),
        RdpResource::HostName("desktop.example.com".to_owned()),
    )
    .await;
    assert!(result.is_err(), "OAuth redirect URIs must not contain a fragment");
}

// oracle: spec MS-RDPBCGR §5.4.5.4; spec MS-RDPBCGR §5.4.5.4.1
#[test]
fn entra_config_requires_no_password_and_disables_credssp() {
    let key = EntraPopKey::generate().expect("generate PoP key");
    let auth = Arc::new(
        EntraAuthSession::from_pop_token(
            "test-pop-token".to_owned(),
            Duration::from_secs(60),
            key,
            RdpResource::HostName("desktop.example.com".to_owned())
                .uri()
                .expect("valid target resource"),
            None,
        )
        .expect("valid Entra session"),
    );

    let builder = || {
        ConfigBuilder::new()
            .with_destination(Destination::new("desktop.example.com").expect("valid destination"))
            .with_entra_auth(Arc::clone(&auth))
            .with_client_build(1)
            .with_client_dir("C:\\")
            .with_client_name("client")
            .with_platform(MajorPlatformType::WINDOWS)
    };
    let config = builder()
        .build()
        .expect("Entra does not require a reusable username or password");

    assert!(config.connector().enable_tls);
    assert!(!config.connector().enable_credssp);
    assert_eq!(
        config.certificate_validation(),
        ironrdp_tls::CertificateValidation::Strict
    );

    // oracle: mutant Entra TLS validation policy guard in ConfigBuilder::build
    let config = builder()
        .with_certificate_validation(ironrdp_tls::CertificateValidation::DangerouslyAcceptInvalidCertificate)
        .build();
    assert!(config.is_err(), "Entra must not accept invalid TLS certificates");

    let config = builder().with_tls(false).build();
    assert!(config.is_err(), "Entra must not permit TLS to be disabled");

    // oracle: mutant Entra certificate-validation override guard in ConfigBuilder::build
    let config = builder()
        .with_certificate_validation_callback(Arc::new(|_, _, _| true))
        .build();
    assert!(
        config.is_err(),
        "Entra must not permit certificate-validation overrides"
    );

    // oracle: mutant Entra RDCleanPath transport guard in ConfigBuilder::build
    let config = builder()
        .with_transport(TransportKind::RDCleanPath {
            url: Url::parse("wss://proxy.example.com/").expect("valid proxy URL"),
        })
        .with_rdcleanpath_token("proxy-token")
        .build();
    assert!(config.is_err(), "Entra requires validated TLS to the RDP server");
}

// oracle: spec MS-RDPBCGR §5.4.5.4.1
#[tokio::test]
async fn entra_redirected_connection_rejects_self_signed_target_certificate() {
    let certified =
        rcgen::generate_simple_self_signed(vec!["localhost".to_owned()]).expect("generate self-signed cert");
    let cert_der = certified.cert.der().to_vec();
    let key_der = tokio_rustls::rustls::pki_types::PrivateKeyDer::Pkcs8(
        tokio_rustls::rustls::pki_types::PrivatePkcs8KeyDer::from(certified.signing_key.serialize_der()),
    );
    let provider = Arc::new(tokio_rustls::rustls::crypto::aws_lc_rs::default_provider());
    let server_config = tokio_rustls::rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .expect("default protocol versions")
        .with_no_client_auth()
        .with_single_cert(vec![certified.cert.der().clone()], key_der)
        .expect("build TLS server config");
    let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(server_config));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback listener");
    let addr = listener.local_addr().expect("listener address");

    let server_task = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept client connection");
        let mut req_buf = [0u8; 256];
        let n = stream.read(&mut req_buf).await.expect("read X.224 request");
        let request = decode::<X224<ConnectionRequest>>(&req_buf[..n])
            .expect("decode X.224 request")
            .0;
        assert_eq!(request.protocol, SecurityProtocol::RDSAAD);

        let confirm = encode_vec(&X224(ConnectionConfirm::Response {
            flags: ResponseFlags::empty(),
            protocol: SecurityProtocol::RDSAAD,
        }))
        .expect("encode X.224 confirm");
        stream.write_all(&confirm).await.expect("write X.224 confirm");

        // The client must reject the self-signed certificate during the TLS handshake even when
        // the Server Redirection PDU reported that certificate.
        if let Ok(mut tls_stream) = acceptor.accept(stream).await {
            let _ = tls_stream.write_all(b"{\"ts_nonce\":\"nonce\"}\0").await;
            let mut buf = [0u8; 64];
            let read = tls_stream.read(&mut buf).await.unwrap_or(0);
            assert_eq!(read, 0, "the client must not send an assertion over untrusted TLS");
        }
    });

    let key = EntraPopKey::generate().expect("generate PoP key");
    let auth = Arc::new(
        EntraAuthSession::from_pop_token(
            "test-pop-token".to_owned(),
            Duration::from_secs(60),
            key,
            RdpResource::HostName("localhost".to_owned())
                .uri()
                .expect("valid target resource"),
            None,
        )
        .expect("valid Entra session"),
    );

    let mut config = ConfigBuilder::new()
        .with_destination(Destination::from_parts("127.0.0.1", addr.port()))
        .with_entra_auth(auth)
        .with_client_build(1)
        .with_client_dir("C:\\")
        .with_client_name("client")
        .with_platform(MajorPlatformType::WINDOWS)
        .with_clipboard(ClipboardType::Disable)
        .build()
        .expect("build Entra config");

    ironrdp_client::__test_apply_server_redirection(
        &mut config,
        &ServerRedirectionPdu {
            session_id: 1,
            target_net_address: Some("127.0.0.1".to_owned()),
            target_fqdn: Some("localhost".to_owned()),
            target_certificate: Some(TargetCertificateContainer::from_certificate_der(cert_der)),
            ..ServerRedirectionPdu::default()
        },
    )
    .expect("apply server redirection");

    let (output_tx, mut output_rx) = output_channel(16);
    let client = RdpClient::new(config, output_tx);
    let local = tokio::task::LocalSet::new();
    let failure = local
        .run_until(async move {
            let client_task = tokio::task::spawn_local(client.run());
            let failure = tokio::time::timeout(Duration::from_secs(10), async {
                loop {
                    match output_rx.recv().await.expect("client output event") {
                        RdpOutputEvent::ConnectionFailure(error) => return format!("{error:?}"),
                        RdpOutputEvent::Connected => {
                            panic!("Entra client connected to an untrusted redirected certificate")
                        }
                        RdpOutputEvent::Terminated(result) => {
                            panic!("session terminated without ConnectionFailure: {result:?}")
                        }
                        _ => {}
                    }
                }
            })
            .await
            .expect("client fails promptly");
            let _ = tokio::time::timeout(Duration::from_secs(5), client_task).await;
            failure
        })
        .await;

    assert!(
        failure.contains("TLS upgrade"),
        "expected TLS upgrade failure, got: {failure}"
    );
    server_task.await.expect("server task completed");
}

// oracle: RFC 5280 §4.1.2.5, §4.2.1.12 and §6.1, Microsoft Entra P2P device CN and tenant DC.
#[tokio::test]
async fn enrolled_peer_accepts_rotating_server_keys_only_for_the_same_signed_device() -> anyhow::Result<()> {
    use ironrdp_client::entra::EntraPeer;
    use rcgen::{CertificateParams, DnType, ExtendedKeyUsagePurpose, Issuer, KeyPair, date_time_ymd};

    const TENANT: &str = "0fe9ea0a-5d8c-4021-9d17-125a351ad833";
    const DEVICE: &str = "ec81d6d1-93e1-4a7e-9770-2225115bcbef";
    let mut signer = CertificateParams::default();
    signer
        .distinguished_name
        .push(DnType::CommonName, "MS-Organization-P2P-Access");
    let key = KeyPair::generate()?;
    let root = signer.self_signed(&key)?;
    let peer = EntraPeer::new(TENANT, DEVICE, root.der())?;
    let request = EntraAuthorization::begin(
        "8aa28d12-42ad-4ae8-8ed5-f8a593d77f63",
        Url::parse("dev.example.client://auth")?,
        RdpResource::HostName("pc".to_owned()),
    )
    .await?
    .with_peer(peer.clone());
    assert_eq!(
        request.authorization_url().path(),
        format!("/{TENANT}/oauth2/v2.0/authorize")
    );

    let issuer = Issuer::from_params(&signer, &key);
    let mut leaf = CertificateParams::new(vec!["192.0.2.1".to_owned()])?;
    leaf.distinguished_name.push(DnType::CommonName, DEVICE);
    leaf.distinguished_name
        .push(DnType::CustomDnType(vec![0, 9, 2342, 19200300, 100, 1, 25]), TENANT);
    leaf.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
    let first = leaf.signed_by(&KeyPair::generate()?, &issuer)?;
    peer.verify(first.der())?;
    let renewed = leaf.signed_by(&KeyPair::generate()?, &issuer)?;
    peer.verify(renewed.der())?;

    // oracle: An exact leaf pin authenticates only that certificate, even across renewal by the same CA.
    let pinned = EntraPeer::from_pinned_server(first.der())?;
    assert_eq!(pinned.tenant_id().to_string(), TENANT);
    assert_eq!(pinned.device_id().to_string(), DEVICE);
    pinned.verify(first.der())?;
    assert!(pinned.verify(renewed.der()).is_err());
    assert!(EntraPeer::from_pinned_server(root.der()).is_err());
    assert!(EntraPeer::new(TENANT, TENANT, root.der())?.verify(first.der()).is_err());
    assert!(EntraPeer::new(DEVICE, DEVICE, root.der())?.verify(first.der()).is_err());
    let other = signer.self_signed(&KeyPair::generate()?)?;
    assert!(
        EntraPeer::new(TENANT, DEVICE, other.der())?
            .verify(first.der())
            .is_err()
    );
    let mut expired = leaf.clone();
    expired.not_after = date_time_ymd(2001, 1, 1);
    let expired = expired.signed_by(&KeyPair::generate()?, &issuer)?;
    assert!(peer.verify(expired.der()).is_err());
    assert!(EntraPeer::from_pinned_server(expired.der()).is_err());
    leaf.extended_key_usages = vec![ExtendedKeyUsagePurpose::ClientAuth];
    let client = leaf.signed_by(&KeyPair::generate()?, &issuer)?;
    assert!(peer.verify(client.der()).is_err());
    assert!(EntraPeer::from_pinned_server(client.der()).is_err());
    Ok(())
}

// oracle: OpenID Connect Core §3.1.3.7 and Microsoft Entra ID token claims reference.
#[tokio::test]
async fn enrolled_sign_in_rejects_another_account_or_token_for_another_request() -> anyhow::Result<()> {
    use base64::Engine as _;
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use ironrdp_client::entra::EntraPeer;

    let tenant = "0fe9ea0a-5d8c-4021-9d17-125a351ad833";
    let client = "8aa28d12-42ad-4ae8-8ed5-f8a593d77f63";
    let root = rcgen::generate_simple_self_signed(vec!["issuer.example".to_owned()])?;
    let peer = EntraPeer::new(tenant, "ec81d6d1-93e1-4a7e-9770-2225115bcbef", root.cert.der())?;
    let renewable = EntraAuthorization::begin(
        client,
        Url::parse("dev.example.client://auth")?,
        RdpResource::HostName("pc".to_owned()),
    )
    .await?
    .with_refreshable_peer_account(peer.clone(), "alice@example.com");
    assert!(
        renewable
            .authorization_url()
            .query_pairs()
            .any(|(k, v)| k == "scope" && v.split_ascii_whitespace().any(|scope| scope == "offline_access"))
    );
    let request = EntraAuthorization::begin(
        client,
        Url::parse("dev.example.client://auth")?,
        RdpResource::HostName("pc".to_owned()),
    )
    .await?
    .with_peer_account(peer, "alice@example.com");
    let query = request
        .authorization_url()
        .query_pairs()
        .into_owned()
        .collect::<std::collections::HashMap<_, _>>();
    assert_eq!(query.get("login_hint").map(String::as_str), Some("alice@example.com"));
    assert_eq!(
        query.get("scope").map(String::as_str),
        Some("ms-device-service://termsrv.wvd.microsoft.com/name/pc/user_impersonation openid profile")
    );
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let claims = serde_json::json!({
        "iss": format!("https://login.microsoftonline.com/{tenant}/v2.0"), "aud": client,
        "nonce": query.get("nonce").expect("request nonce"), "sub": "user", "nbf": now,
        "exp": now + 3600, "preferred_username": "Alice@example.com"
    });
    let check = |payload: &serde_json::Value| {
        request.__test_check_account(&format!(
            "header.{}.signature",
            URL_SAFE_NO_PAD.encode(payload.to_string())
        ))
    };
    let profile_id = check(&claims)?;
    let mut later = claims.clone();
    later["nbf"] = serde_json::json!(now + 5);
    assert_eq!(check(&later)?, profile_id);
    later["sub"] = serde_json::json!("different-user");
    assert_ne!(check(&later)?, profile_id);
    for (key, other) in [
        ("nbf", serde_json::json!(now + 600)),
        ("preferred_username", serde_json::json!("bob@example.com")),
        ("nonce", serde_json::json!("stale")),
        ("iss", serde_json::json!("https://example.com/v2.0")),
        ("aud", serde_json::json!("another client")),
        ("exp", serde_json::json!(now)),
    ] {
        let mut invalid = claims.clone();
        invalid[key] = other;
        assert!(check(&invalid).is_err(), "must check {key}");
    }
    Ok(())
}

// oracle: OAuth 2.0 §6, OpenID Connect Core §12.2 and MS-RDPBCGR §4.11.4.
#[tokio::test]
async fn renews_for_the_original_account_with_a_fresh_pop_key_and_rotates_credentials() -> anyhow::Result<()> {
    use base64::Engine as _;
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use ironrdp_client::entra::EntraPeer;

    let tenant = "0fe9ea0a-5d8c-4021-9d17-125a351ad833";
    let client = "8aa28d12-42ad-4ae8-8ed5-f8a593d77f63";
    let root = rcgen::generate_simple_self_signed(vec!["issuer.example".to_owned()])?;
    let peer = EntraPeer::new(tenant, "ec81d6d1-93e1-4a7e-9770-2225115bcbef", root.cert.der())?;
    // oracle: spec RFC 6749 §3.1.2.3 and §4.1.3, exact registered URI in both requests.
    let redirect = "msauth.dev.example.Client://auth";
    let begin = || async {
        let request =
            EntraAuthorization::begin_with_redirect_uri(client, redirect, RdpResource::HostName("pc".to_owned()))
                .await?;
        anyhow::Ok(request.with_refreshable_peer_account(peer.clone(), "alice@example.com"))
    };
    let first = begin().await?;
    let registered = first
        .authorization_url()
        .query_pairs()
        .find(|(key, _)| key == "redirect_uri");
    assert_eq!(registered.map(|(_, value)| value).as_deref(), Some(redirect));
    let nonce = first
        .authorization_url()
        .query_pairs()
        .find(|(k, _)| k == "nonce")
        .unwrap()
        .1;
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let mut claims = serde_json::json!({
        "iss": format!("https://login.microsoftonline.com/{tenant}/v2.0"), "aud": client,
        "nonce": nonce, "sub": "user", "nbf": now, "exp": now + 3600, "preferred_username": "alice@example.com"
    });
    let response = |claims: &serde_json::Value, replacement: Option<&str>| {
        serde_json::json!({
            "token_type": "pop", "access_token": "test-access", "expires_in": 3600,
            "id_token": format!("header.{}.signature",URL_SAFE_NO_PAD.encode(claims.to_string())),
            "refresh_token": replacement,
        })
        .to_string()
    };
    let fields = |form: &str| {
        url::form_urlencoded::parse(form.as_bytes())
            .into_owned()
            .collect::<std::collections::HashMap<_, _>>()
    };
    let (form, auth) = first.__test_exchange(None, &response(&claims, Some("first+token")))?;
    assert_eq!(fields(&form)["redirect_uri"], redirect);
    let mut auth = auth.expect("initial sign-in");
    let credential = auth.take_refresh_credential().expect("issued credential");
    assert!(auth.take_refresh_credential().is_none());
    let profile = auth.profile_id().expect("verified subject");
    let saved = Some((credential.as_str(), profile));
    assert!(!format!("{auth:?}").contains("first+token"));
    let mut absent_nonce = claims.clone();
    absent_nonce.as_object_mut().unwrap().remove("nonce");
    let (renewal, renewed) = begin()
        .await?
        .__test_exchange(saved, &response(&absent_nonce, Some("second")))?;
    let params = fields(&renewal);
    assert_eq!(params["redirect_uri"], redirect);
    assert_eq!(params["grant_type"], "refresh_token");
    assert_eq!(params["refresh_token"], "first+token");
    assert_eq!(params["scope"], fields(&form)["scope"]);
    assert_ne!(params["req_cnf"], fields(&form)["req_cnf"]);
    assert!(!params.contains_key("code_verifier"));
    let mut renewed = renewed.expect("renewed sign-in");
    assert_eq!(renewed.profile_id(), Some(profile));
    let next = renewed.take_refresh_credential().expect("rotated credential");
    let (retry, retained) = begin()
        .await?
        .__test_exchange(Some((&next, profile)), &response(&claims, None))?;
    assert_eq!(fields(&retry)["refresh_token"], "second");
    assert!(retained.unwrap().take_refresh_credential().as_deref() == Some(&*next));
    let missing_id = r#"{"token_type":"pop","access_token":"test-access","expires_in":3600}"#;
    assert!(begin().await?.__test_exchange(saved, missing_id)?.1.is_none());
    claims["nonce"] = serde_json::json!("wrong-nonce");
    assert!(begin().await?.__test_exchange(saved, &response(&claims, None)).is_err());
    absent_nonce["sub"] = serde_json::json!("another-subject");
    assert!(
        begin()
            .await?
            .__test_exchange(saved, &response(&absent_nonce, None))
            .is_err()
    );
    Ok(())
}
