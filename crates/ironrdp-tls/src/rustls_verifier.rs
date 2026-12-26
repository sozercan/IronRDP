use core::time::Duration;
use std::io;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use tokio_rustls::rustls;
use tokio_rustls::rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use tokio_rustls::rustls::crypto::CryptoProvider;
use tokio_rustls::rustls::pki_types::ServerName;

use crate::{CertificateValidation, CertificateValidationCallback};

/// Builds the rustls client configuration used by an RDP transport.
///
/// A callback augments strict platform-root and server-name validation.
/// Combining a callback with the dangerous policy is rejected because the callback would never observe a validation failure.
///
/// The crypto provider is the process-level default if one is installed, otherwise the one this crate's features name:
/// aws-lc-rs with `rustls-aws-lc-rs` (including when both provider features are on), ring with `rustls-ring` alone.
/// That provider is passed to rustls explicitly and is not installed as the process-level default.
/// Without either feature, rustls selects the provider from its own enabled provider features
/// and installs it as the process-level default.
///
/// # Panics
///
/// Panics if no process-level crypto provider is installed, neither the `rustls-aws-lc-rs` nor the `rustls-ring`
/// feature of this crate is enabled, and rustls cannot unambiguously select a provider from its enabled features.
pub fn rustls_client_config(
    certificate_validation: CertificateValidation,
    endpoint: &str,
    callback: Option<CertificateValidationCallback>,
) -> io::Result<rustls::ClientConfig> {
    let provider = crypto_provider();
    let verifier = server_cert_verifier(&provider, certificate_validation, endpoint, callback)?;
    let mut config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(io::Error::other)?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_no_client_auth();
    config.key_log = Arc::new(rustls::KeyLogFile::new());
    config.resumption = rustls::client::Resumption::disabled();
    Ok(config)
}

/// Returns the process-level default provider if one is installed,
/// otherwise the provider named by this crate's features.
fn crypto_provider() -> Arc<CryptoProvider> {
    if let Some(provider) = CryptoProvider::get_default() {
        return Arc::clone(provider);
    }

    feature_crypto_provider()
}

/// Passed to rustls explicitly, so providers compiled in by other dependencies do not affect it.
#[cfg(feature = "rustls-aws-lc-rs")]
fn feature_crypto_provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::aws_lc_rs::default_provider())
}

/// Passed to rustls explicitly, so providers compiled in by other dependencies do not affect it.
#[cfg(all(feature = "rustls-ring", not(feature = "rustls-aws-lc-rs")))]
#[expect(
    deprecated,
    reason = "rustls deprecates its ring provider, which `rustls-ring` selects on purpose"
)]
fn feature_crypto_provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// Without a provider feature (`rustls-no-provider`, or `rustls-verifier` alone),
/// rustls picks the provider from its own crate features and installs it as the process default,
/// as `ClientConfig::builder()` always did for this crate.
/// rustls offers no other public API for that choice:
/// `CryptoProvider::get_default_or_install_from_crate_features` is crate-private.
/// If a rustls release removes `ClientConfig::builder` without a public replacement,
/// this branch must instead fail with an error asking for a provider feature or a process-level default,
/// and `ironrdp-rdpeudp-tokio` must forward its provider features to this crate.
#[cfg(not(any(feature = "rustls-aws-lc-rs", feature = "rustls-ring")))]
#[expect(
    deprecated,
    reason = "`ClientConfig::builder` is the only public API that selects a provider from rustls' crate features"
)]
fn feature_crypto_provider() -> Arc<CryptoProvider> {
    Arc::clone(rustls::ClientConfig::builder().crypto_provider())
}

fn server_cert_verifier(
    provider: &Arc<CryptoProvider>,
    certificate_validation: CertificateValidation,
    endpoint: &str,
    callback: Option<CertificateValidationCallback>,
) -> io::Result<Arc<dyn ServerCertVerifier>> {
    if callback.is_some() && certificate_validation != CertificateValidation::Strict {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a certificate-validation callback requires strict validation",
        ));
    }

    let verifier: Arc<dyn ServerCertVerifier> = match certificate_validation {
        CertificateValidation::Strict => strict_verifier(provider)?,
        CertificateValidation::DangerouslyAcceptInvalidCertificate => Arc::new(NoCertificateVerification),
    };

    Ok(match callback {
        Some(callback) => Arc::new(CallbackVerifier {
            verifier,
            endpoint: endpoint.to_owned(),
            callback,
        }),
        None => verifier,
    })
}

#[cfg(not(target_os = "ios"))]
fn strict_verifier(provider: &Arc<CryptoProvider>) -> io::Result<Arc<dyn ServerCertVerifier>> {
    let verifier = rustls::client::WebPkiServerVerifier::builder_with_provider(
        platform_root_certificates()?,
        Arc::clone(provider),
    )
    .build()
    .map_err(io::Error::other)?;
    Ok(verifier)
}

/// iOS does not let an application list the roots it trusts, so the system evaluates the certificate itself.
#[cfg(target_os = "ios")]
fn strict_verifier(provider: &Arc<CryptoProvider>) -> io::Result<Arc<dyn ServerCertVerifier>> {
    let verifier = rustls_platform_verifier::Verifier::new(Arc::clone(provider)).map_err(io::Error::other)?;
    Ok(Arc::new(BoundedVerifier {
        verifier: Arc::new(verifier),
        limit: EVALUATION_LIMIT,
    }))
}

/// How long iOS may take to evaluate a certificate.
///
/// It usually takes less than a second.
#[cfg(target_os = "ios")]
const EVALUATION_LIMIT: Duration = Duration::from_secs(10);

/// The most evaluations at once in this process, with those that nobody waits for any more.
#[cfg(target_os = "ios")]
const MAX_EVALUATIONS: usize = 4;

#[cfg(target_os = "ios")]
static EVALUATIONS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// One of the evaluations at once, until it ends.
#[cfg(target_os = "ios")]
struct Evaluation;

#[cfg(target_os = "ios")]
impl Evaluation {
    fn start() -> Option<Self> {
        use core::sync::atomic::Ordering;

        EVALUATIONS
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
                (count < MAX_EVALUATIONS).then_some(count + 1)
            })
            .ok()
            .map(|_| Self)
    }
}

#[cfg(target_os = "ios")]
impl Drop for Evaluation {
    fn drop(&mut self) {
        EVALUATIONS.fetch_sub(1, core::sync::atomic::Ordering::Relaxed);
    }
}

/// Fails the validation if it takes longer than `limit`.
///
/// iOS evaluates certificates in another process, which was seen to answer after more than a minute.
/// Until then, the handshake would block its thread, and servers drop a client that takes this long.
#[cfg(target_os = "ios")]
#[derive(Debug)]
struct BoundedVerifier {
    verifier: Arc<dyn ServerCertVerifier>,
    limit: Duration,
}

#[cfg(target_os = "ios")]
impl ServerCertVerifier for BoundedVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &rustls::pki_types::CertificateDer<'_>,
        intermediates: &[rustls::pki_types::CertificateDer<'_>],
        server_name: &ServerName<'_>,
        ocsp_response: &[u8],
        now: rustls::pki_types::UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        // UNTESTED: a late or missing answer must fail the validation, or a handshake hangs or accepts a certificate
        // that nobody evaluated. Only iOS compiles this, and tests do not run there.
        // When changing this, check it on another platform with a verifier that sleeps for longer than `limit`,
        // one that answers in time with either result, and more than `MAX_EVALUATIONS` that sleep at once.
        let Some(evaluation) = Evaluation::start() else {
            return Err(rustls::Error::General(
                "iOS has not finished validating other certificates".to_owned(),
            ));
        };
        let verifier = Arc::clone(&self.verifier);
        let end_entity = end_entity.clone().into_owned();
        let intermediates: Vec<_> = intermediates.iter().map(|cert| cert.clone().into_owned()).collect();
        let server_name = server_name.to_owned();
        let ocsp_response = ocsp_response.to_vec();
        let (sender, result) = std::sync::mpsc::sync_channel(1);
        // Nothing can cancel an evaluation, so a late one ends on its own, and nobody gets its result.
        std::thread::Builder::new()
            .name("certificate".to_owned())
            .spawn(move || {
                let _evaluation = evaluation;
                let result =
                    verifier.verify_server_cert(&end_entity, &intermediates, &server_name, &ocsp_response, now);
                let _ = sender.send(result);
            })
            .map_err(|error| rustls::Error::General(format!("unable to validate the certificate: {error}")))?;
        result.recv_timeout(self.limit).unwrap_or_else(|_| {
            Err(rustls::Error::General(
                "iOS did not validate the certificate in time".to_owned(),
            ))
        })
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.verifier.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.verifier.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.verifier.supported_verify_schemes()
    }
}

/// How long loaded platform roots are reused.
///
/// A root the user adds or stops trusting takes effect after at most this long.
const PLATFORM_ROOTS_MAX_AGE: Duration = Duration::from_secs(5 * 60);

struct PlatformRoots {
    store: Arc<rustls::RootCertStore>,
    loaded_at: Instant,
}

static PLATFORM_ROOTS: Mutex<Option<PlatformRoots>> = Mutex::new(None);

/// Returns the root certificates the platform trusts, loading them if they were not loaded in the last five minutes.
///
/// Loading can take longer than the rest of a connection on a local network.
/// On macOS, which evaluates the trust settings of every certificate, it takes about 150 ms.
/// Every strict TLS configuration needs the roots, so an application can call this on a background thread before it
/// connects.
/// A connection that starts during the load waits for it instead of loading them again.
///
/// # Errors
///
/// Returns an error if the platform certificate store has no usable root. The next call tries again.
/// That is always so on iOS, where strict TLS configurations do not need the roots.
pub fn platform_root_certificates() -> io::Result<Arc<rustls::RootCertStore>> {
    let mut roots = PLATFORM_ROOTS.lock().unwrap_or_else(PoisonError::into_inner);
    // UNTESTED: roots older than the limit must be loaded again, or a root the user stopped trusting stays accepted
    // for as long as the process runs.
    // When changing this condition, check it with a shorter limit.
    if let Some(roots) = roots
        .as_ref()
        .filter(|roots| roots.loaded_at.elapsed() < PLATFORM_ROOTS_MAX_AGE)
    {
        return Ok(Arc::clone(&roots.store));
    }

    let store = Arc::new(load_platform_root_certificates()?);
    *roots = Some(PlatformRoots {
        store: Arc::clone(&store),
        loaded_at: Instant::now(),
    });
    Ok(store)
}

fn load_platform_root_certificates() -> io::Result<rustls::RootCertStore> {
    let native_certificates = rustls_native_certs::load_native_certs();
    let mut roots = rustls::RootCertStore::empty();
    let (added, _) = roots.add_parsable_certificates(native_certificates.certs);
    if added == 0 {
        return Err(io::Error::other(
            "the platform certificate store contains no usable roots",
        ));
    }

    Ok(roots)
}

struct CallbackVerifier {
    verifier: Arc<dyn ServerCertVerifier>,
    endpoint: String,
    callback: CertificateValidationCallback,
}

impl core::fmt::Debug for CallbackVerifier {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("CallbackVerifier")
    }
}

impl ServerCertVerifier for CallbackVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &rustls::pki_types::CertificateDer<'_>,
        intermediates: &[rustls::pki_types::CertificateDer<'_>],
        server_name: &ServerName<'_>,
        ocsp_response: &[u8],
        now: rustls::pki_types::UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        match self
            .verifier
            .verify_server_cert(end_entity, intermediates, server_name, ocsp_response, now)
        {
            Ok(verified) => Ok(verified),
            Err(error) if (self.callback)(end_entity.as_ref(), &self.endpoint, &error.to_string()) => {
                Ok(ServerCertVerified::assertion())
            }
            Err(error) => Err(error),
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.verifier.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.verifier.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.verifier.supported_verify_schemes()
    }
}

#[derive(Debug)]
struct NoCertificateVerification;

impl ServerCertVerifier for NoCertificateVerification {
    fn verify_server_cert(
        &self,
        _: &rustls::pki_types::CertificateDer<'_>,
        _: &[rustls::pki_types::CertificateDer<'_>],
        _: &ServerName<'_>,
        _: &[u8],
        _: rustls::pki_types::UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _: &[u8],
        _: &rustls::pki_types::CertificateDer<'_>,
        _: &rustls::DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _: &[u8],
        _: &rustls::pki_types::CertificateDer<'_>,
        _: &rustls::DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        vec![
            rustls::SignatureScheme::RSA_PKCS1_SHA1,
            rustls::SignatureScheme::ECDSA_SHA1_Legacy,
            rustls::SignatureScheme::RSA_PKCS1_SHA256,
            rustls::SignatureScheme::ECDSA_NISTP256_SHA256,
            rustls::SignatureScheme::RSA_PKCS1_SHA384,
            rustls::SignatureScheme::ECDSA_NISTP384_SHA384,
            rustls::SignatureScheme::RSA_PKCS1_SHA512,
            rustls::SignatureScheme::ECDSA_NISTP521_SHA512,
            rustls::SignatureScheme::RSA_PSS_SHA256,
            rustls::SignatureScheme::RSA_PSS_SHA384,
            rustls::SignatureScheme::RSA_PSS_SHA512,
            rustls::SignatureScheme::ED25519,
            rustls::SignatureScheme::ED448,
        ]
    }
}
