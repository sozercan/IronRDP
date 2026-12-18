//! An administrator-enrolled Microsoft Entra P2P identity for an RDP server.

use std::time::SystemTime;

use anyhow::{Context as _, ensure};
use rustls_pki_types::{CertificateDer, TrustAnchor, UnixTime};
use uuid::Uuid;
use x509_cert::Certificate;
use x509_cert::der::Decode as _;
use x509_cert::der::asn1::ObjectIdentifier;
use x509_cert::time::Validity;

/// A Windows device and its organization's public P2P signing certificate.
///
/// Obtain all three values from a trusted administrator independently of the RDP connection.
/// Never derive a trust anchor from the certificate chain sent by the server.
#[derive(Clone)]
pub struct EntraPeer {
    pub(super) tenant: Uuid,
    device: Uuid,
    issuer: TrustAnchor<'static>,
    validity: Validity,
}

impl EntraPeer {
    /// Enroll the DER-encoded P2P signing certificate for this device alone.
    pub fn new(tenant: &str, device: &str, issuer: &[u8]) -> anyhow::Result<Self> {
        let signer = Certificate::from_der(issuer).context("invalid Entra P2P signing certificate")?;
        let issuer = webpki::anchor_from_trusted_cert(&CertificateDer::from(issuer))?.to_owned();
        let peer = Self {
            tenant: Uuid::parse_str(tenant).context("invalid Entra tenant ID")?,
            device: Uuid::parse_str(device).context("invalid Entra device ID")?,
            issuer,
            validity: *signer.tbs_certificate().validity(),
        };
        ensure!(!peer.tenant.is_nil() && !peer.device.is_nil(), "empty Entra identity");
        peer.check_issuer_time(SystemTime::now())?;
        Ok(peer)
    }

    fn check_issuer_time(&self, now: SystemTime) -> anyhow::Result<()> {
        ensure!(
            self.validity.not_before.to_system_time() <= now && now <= self.validity.not_after.to_system_time(),
            "Entra P2P signing certificate is outside its validity period"
        );
        Ok(())
    }

    /// Verify a directly signed, current TLS server certificate with the enrolled CN and DC.
    pub fn verify(&self, der: &[u8]) -> anyhow::Result<()> {
        const SERVER_AUTH: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.3.6.1.5.5.7.3.1");
        const CN: ObjectIdentifier = ObjectIdentifier::new_unwrap("2.5.4.3");
        const DC: ObjectIdentifier = ObjectIdentifier::new_unwrap("0.9.2342.19200300.100.1.25");

        let now = SystemTime::now();
        self.check_issuer_time(now)?;
        let cert = CertificateDer::from(der);
        webpki::EndEntityCert::try_from(&cert)?.verify_for_usage(
            webpki::ALL_VERIFICATION_ALGS,
            core::slice::from_ref(&self.issuer),
            &[],
            UnixTime::since_unix_epoch(now.duration_since(SystemTime::UNIX_EPOCH)?),
            webpki::KeyUsage::required(SERVER_AUTH.as_bytes()),
            None,
            None,
        )?;
        let leaf = Certificate::from_der(der)?;
        let subject = leaf.tbs_certificate().subject();
        for (oid, expected) in [(CN, self.device), (DC, self.tenant)] {
            let mut attributes = subject.iter().filter(|attr| attr.oid == oid);
            let value = attributes.next().context("missing Entra peer identity")?.value.value();
            ensure!(
                attributes.next().is_none() && Uuid::parse_str(core::str::from_utf8(value)?)? == expected,
                "unexpected Entra peer identity"
            );
        }
        Ok(())
    }
}
