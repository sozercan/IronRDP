//! A Microsoft Entra P2P identity for an RDP server.

use std::time::SystemTime;

use anyhow::{Context as _, ensure};
use rustls_pki_types::{CertificateDer, TrustAnchor, UnixTime};
use uuid::Uuid;
use x509_cert::Certificate;
use x509_cert::der::Decode as _;
use x509_cert::der::asn1::ObjectIdentifier;
use x509_cert::ext::pkix::{BasicConstraints, ExtendedKeyUsage, KeyUsage};
use x509_cert::time::Validity;

const SERVER_AUTH: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.3.6.1.5.5.7.3.1");

#[derive(Clone)]
enum Pin {
    Issuer(TrustAnchor<'static>),
    Server(Vec<u8>),
}

/// A Windows device bound to an independently trusted issuer or exact server certificate.
#[derive(Clone)]
pub struct EntraPeer {
    pub(super) tenant: Uuid,
    device: Uuid,
    pin: Pin,
    validity: Validity,
}

impl EntraPeer {
    /// Enroll the DER-encoded P2P signing certificate for this device alone.
    /// Obtain all three values from a trusted administrator independently of the RDP connection.
    pub fn new(tenant: &str, device: &str, issuer: &[u8]) -> anyhow::Result<Self> {
        let signer = Certificate::from_der(issuer).context("invalid Entra P2P signing certificate")?;
        let issuer = webpki::anchor_from_trusted_cert(&CertificateDer::from(issuer))?.to_owned();
        let peer = Self {
            tenant: Uuid::parse_str(tenant).context("invalid Entra tenant ID")?,
            device: Uuid::parse_str(device).context("invalid Entra device ID")?,
            pin: Pin::Issuer(issuer),
            validity: *signer.tbs_certificate().validity(),
        };
        peer.check_pin(SystemTime::now())?;
        Ok(peer)
    }

    /// Pin an exact DER leaf obtained over an independently authenticated channel to the PC.
    ///
    /// The caller must authenticate the device out of band. This checks the certificate's
    /// intended use and identity, but cannot establish the issuer's trustworthiness.
    /// Never use a certificate from an unauthenticated RDP connection as the pin.
    pub fn from_pinned_server(der: &[u8]) -> anyhow::Result<Self> {
        webpki::EndEntityCert::try_from(&CertificateDer::from(der))?;
        let cert = Certificate::from_der(der)?;
        let leaf = cert.tbs_certificate();
        ensure!(
            !leaf.get_extension::<BasicConstraints>()?.is_some_and(|(_, bc)| bc.ca)
                && leaf
                    .get_extension::<KeyUsage>()?
                    .is_none_or(|(_, ku)| ku.digital_signature())
                && leaf
                    .get_extension::<ExtendedKeyUsage>()?
                    .is_some_and(|(_, eku)| eku.0.contains(&SERVER_AUTH)),
            "expected an Entra TLS server certificate"
        );
        let (tenant, device) = identity(&cert)?;
        let peer = Self {
            tenant,
            device,
            pin: Pin::Server(der.to_owned()),
            validity: *leaf.validity(),
        };
        peer.check_pin(SystemTime::now())?;
        Ok(peer)
    }

    /// The tenant in the server's domain component.
    pub fn tenant_id(&self) -> Uuid {
        self.tenant
    }

    /// The device in the server's common name.
    pub fn device_id(&self) -> Uuid {
        self.device
    }

    fn check_pin(&self, now: SystemTime) -> anyhow::Result<()> {
        ensure!(!self.tenant.is_nil() && !self.device.is_nil(), "empty Entra identity");
        ensure!(
            self.validity.not_before.to_system_time() <= now && now <= self.validity.not_after.to_system_time(),
            "Entra P2P certificate is outside its validity period"
        );
        Ok(())
    }

    /// Verify the pinned leaf or a directly signed, current TLS server certificate with the enrolled CN and DC.
    pub fn verify(&self, der: &[u8]) -> anyhow::Result<()> {
        let now = SystemTime::now();
        self.check_pin(now)?;
        match &self.pin {
            Pin::Server(expected) => ensure!(der == expected, "Entra server certificate changed"),
            Pin::Issuer(issuer) => {
                let cert = CertificateDer::from(der);
                webpki::EndEntityCert::try_from(&cert)?.verify_for_usage(
                    webpki::ALL_VERIFICATION_ALGS,
                    core::slice::from_ref(issuer),
                    &[],
                    UnixTime::since_unix_epoch(now.duration_since(SystemTime::UNIX_EPOCH)?),
                    webpki::KeyUsage::required(SERVER_AUTH.as_bytes()),
                    None,
                    None,
                )?;
                ensure!(
                    identity(&Certificate::from_der(der)?)? == (self.tenant, self.device),
                    "unexpected Entra peer identity"
                );
            }
        }
        Ok(())
    }
}

fn identity(cert: &Certificate) -> anyhow::Result<(Uuid, Uuid)> {
    const CN: ObjectIdentifier = ObjectIdentifier::new_unwrap("2.5.4.3");
    const DC: ObjectIdentifier = ObjectIdentifier::new_unwrap("0.9.2342.19200300.100.1.25");

    let attribute = |oid| -> anyhow::Result<Uuid> {
        let mut attributes = cert.tbs_certificate().subject().iter().filter(|attr| attr.oid == oid);
        let value = attributes.next().context("missing Entra peer identity")?.value.value();
        ensure!(attributes.next().is_none(), "ambiguous Entra peer identity");
        Ok(Uuid::parse_str(core::str::from_utf8(value)?)?)
    };
    Ok((attribute(DC)?, attribute(CN)?))
}
