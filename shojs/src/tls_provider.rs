//! Pure-Rust [`rustls::crypto::CryptoProvider`] backed by RustCrypto and
//! dalek crates (`rsa` 0.10+, `p256`, `p384`, `ed25519-dalek`, `x25519-dalek`,
//! `aes-gcm`, `chacha20poly1305`, `sha2`, `hmac`).
//!
//! Replaces third-party wrapper providers so `shojs` stays pure Rust with
//! zero C/`*-sys` crates, no vulnerable `rsa 0.9` dependency, and no unused
//! QUIC surface.

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use aead::{AeadInPlace, Buffer, KeyInit, KeySizeUser};
use digest::{Digest, OutputSizeUser};
use hmac::Mac;
use pkcs8::{AssociatedOid, DecodePrivateKey as Pkcs8DecodePrivateKey};
use rand_core::{OsRng, RngCore};
use rsa::pkcs1::{DecodeRsaPrivateKey, DecodeRsaPublicKey};
use rsa::pkcs8::DecodePrivateKey as RsaDecodePrivateKey;
use rsa::traits::PublicKeyParts;
use rustls::crypto::cipher::{
    self, AeadKey, BorrowedPayload, InboundOpaqueMessage, InboundPlainMessage, Iv, KeyBlockShape,
    MessageDecrypter, MessageEncrypter, NONCE_LEN, OutboundOpaqueMessage, OutboundPlainMessage,
    PrefixedPayload, Tls12AeadAlgorithm, Tls13AeadAlgorithm, UnsupportedOperationError,
};
use rustls::crypto::{
    ActiveKeyExchange, CipherSuiteCommon, CryptoProvider, GetRandomFailed, KeyExchangeAlgorithm,
    KeyProvider, SecureRandom, SharedSecret, SupportedKxGroup, WebPkiSupportedAlgorithms, hash,
    tls12, tls13,
};
use rustls::sign::{Signer, SigningKey};
use rustls::{
    CipherSuite, ConnectionTrafficSecrets, ContentType, NamedGroup, PeerMisbehaved,
    ProtocolVersion, SignatureAlgorithm, SignatureScheme, SupportedCipherSuite, Tls12CipherSuite,
    Tls13CipherSuite,
};
use rustls_pki_types::{
    AlgorithmIdentifier, InvalidSignature, PrivateKeyDer, SignatureVerificationAlgorithm, alg_id,
};
use sec1::EcPrivateKey;
use signature::hazmat::PrehashVerifier;
use signature::{RandomizedSigner, SignatureEncoding, Signer as SigSigner};

/// Builds the pure-Rust `rustls` crypto provider used by `shojs`.
pub(crate) fn provider() -> CryptoProvider {
    CryptoProvider {
        cipher_suites: ALL_CIPHER_SUITES.to_vec(),
        kx_groups: ALL_KX_GROUPS.to_vec(),
        signature_verification_algorithms: VERIFY_ALGORITHMS,
        secure_random: &Provider,
        key_provider: &Provider,
    }
}

#[derive(Debug)]
struct Provider;

impl SecureRandom for Provider {
    fn fill(&self, bytes: &mut [u8]) -> Result<(), GetRandomFailed> {
        OsRng.try_fill_bytes(bytes).map_err(|_| GetRandomFailed)
    }
}

impl KeyProvider for Provider {
    fn load_private_key(
        &self,
        key_der: PrivateKeyDer<'static>,
    ) -> Result<Arc<dyn SigningKey>, rustls::Error> {
        load_any_private_key(&key_der)
    }
}

// =========================================================================
// Cipher suites
// =========================================================================

const TLS12_ECDSA_SCHEMES: &[SignatureScheme] = &[
    SignatureScheme::ECDSA_NISTP256_SHA256,
    SignatureScheme::ECDSA_NISTP384_SHA384,
    SignatureScheme::ED25519,
];

const TLS12_RSA_SCHEMES: &[SignatureScheme] = &[
    SignatureScheme::RSA_PSS_SHA256,
    SignatureScheme::RSA_PSS_SHA384,
    SignatureScheme::RSA_PSS_SHA512,
    SignatureScheme::RSA_PKCS1_SHA256,
    SignatureScheme::RSA_PKCS1_SHA384,
    SignatureScheme::RSA_PKCS1_SHA512,
];

const TLS13_AES_128_GCM_SHA256: SupportedCipherSuite =
    SupportedCipherSuite::Tls13(&Tls13CipherSuite {
        common: CipherSuiteCommon {
            suite: CipherSuite::TLS13_AES_128_GCM_SHA256,
            hash_provider: HASH_SHA256,
            confidentiality_limit: 1 << 24,
        },
        hkdf_provider: &tls13::HkdfUsingHmac(HMAC_SHA256),
        aead_alg: &Tls13Aead::<aes_gcm::Aes128Gcm>(PhantomData),
        quic: None,
    });

const TLS13_AES_256_GCM_SHA384: SupportedCipherSuite =
    SupportedCipherSuite::Tls13(&Tls13CipherSuite {
        common: CipherSuiteCommon {
            suite: CipherSuite::TLS13_AES_256_GCM_SHA384,
            hash_provider: HASH_SHA384,
            confidentiality_limit: 1 << 24,
        },
        hkdf_provider: &tls13::HkdfUsingHmac(HMAC_SHA384),
        aead_alg: &Tls13Aead::<aes_gcm::Aes256Gcm>(PhantomData),
        quic: None,
    });

const TLS13_CHACHA20_POLY1305_SHA256: SupportedCipherSuite =
    SupportedCipherSuite::Tls13(&Tls13CipherSuite {
        common: CipherSuiteCommon {
            suite: CipherSuite::TLS13_CHACHA20_POLY1305_SHA256,
            hash_provider: HASH_SHA256,
            confidentiality_limit: u64::MAX,
        },
        hkdf_provider: &tls13::HkdfUsingHmac(HMAC_SHA256),
        aead_alg: &Tls13Aead::<chacha20poly1305::ChaCha20Poly1305>(PhantomData),
        quic: None,
    });

const TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256: SupportedCipherSuite =
    SupportedCipherSuite::Tls12(&Tls12CipherSuite {
        common: CipherSuiteCommon {
            suite: CipherSuite::TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256,
            hash_provider: HASH_SHA256,
            confidentiality_limit: 1 << 24,
        },
        kx: KeyExchangeAlgorithm::ECDHE,
        sign: TLS12_ECDSA_SCHEMES,
        aead_alg: &Tls12Gcm::<aes_gcm::Aes128Gcm>(PhantomData),
        prf_provider: &tls12::PrfUsingHmac(HMAC_SHA256),
    });

const TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384: SupportedCipherSuite =
    SupportedCipherSuite::Tls12(&Tls12CipherSuite {
        common: CipherSuiteCommon {
            suite: CipherSuite::TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384,
            hash_provider: HASH_SHA384,
            confidentiality_limit: 1 << 24,
        },
        kx: KeyExchangeAlgorithm::ECDHE,
        sign: TLS12_ECDSA_SCHEMES,
        aead_alg: &Tls12Gcm::<aes_gcm::Aes256Gcm>(PhantomData),
        prf_provider: &tls12::PrfUsingHmac(HMAC_SHA384),
    });

const TLS_ECDHE_ECDSA_WITH_CHACHA20_POLY1305_SHA256: SupportedCipherSuite =
    SupportedCipherSuite::Tls12(&Tls12CipherSuite {
        common: CipherSuiteCommon {
            suite: CipherSuite::TLS_ECDHE_ECDSA_WITH_CHACHA20_POLY1305_SHA256,
            hash_provider: HASH_SHA256,
            confidentiality_limit: u64::MAX,
        },
        kx: KeyExchangeAlgorithm::ECDHE,
        sign: TLS12_ECDSA_SCHEMES,
        aead_alg: &Tls12ChaCha20Poly1305,
        prf_provider: &tls12::PrfUsingHmac(HMAC_SHA256),
    });

const TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256: SupportedCipherSuite =
    SupportedCipherSuite::Tls12(&Tls12CipherSuite {
        common: CipherSuiteCommon {
            suite: CipherSuite::TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,
            hash_provider: HASH_SHA256,
            confidentiality_limit: 1 << 24,
        },
        kx: KeyExchangeAlgorithm::ECDHE,
        sign: TLS12_RSA_SCHEMES,
        aead_alg: &Tls12Gcm::<aes_gcm::Aes128Gcm>(PhantomData),
        prf_provider: &tls12::PrfUsingHmac(HMAC_SHA256),
    });

const TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384: SupportedCipherSuite =
    SupportedCipherSuite::Tls12(&Tls12CipherSuite {
        common: CipherSuiteCommon {
            suite: CipherSuite::TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384,
            hash_provider: HASH_SHA384,
            confidentiality_limit: 1 << 24,
        },
        kx: KeyExchangeAlgorithm::ECDHE,
        sign: TLS12_RSA_SCHEMES,
        aead_alg: &Tls12Gcm::<aes_gcm::Aes256Gcm>(PhantomData),
        prf_provider: &tls12::PrfUsingHmac(HMAC_SHA384),
    });

const TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305_SHA256: SupportedCipherSuite =
    SupportedCipherSuite::Tls12(&Tls12CipherSuite {
        common: CipherSuiteCommon {
            suite: CipherSuite::TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305_SHA256,
            hash_provider: HASH_SHA256,
            confidentiality_limit: u64::MAX,
        },
        kx: KeyExchangeAlgorithm::ECDHE,
        sign: TLS12_RSA_SCHEMES,
        aead_alg: &Tls12ChaCha20Poly1305,
        prf_provider: &tls12::PrfUsingHmac(HMAC_SHA256),
    });

const ALL_CIPHER_SUITES: &[SupportedCipherSuite] = &[
    TLS13_AES_128_GCM_SHA256,
    TLS13_AES_256_GCM_SHA384,
    TLS13_CHACHA20_POLY1305_SHA256,
    TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256,
    TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384,
    TLS_ECDHE_ECDSA_WITH_CHACHA20_POLY1305_SHA256,
    TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,
    TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384,
    TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305_SHA256,
];

// =========================================================================
// Hash & HMAC
// =========================================================================

trait HashAlgTag: Digest + Clone + Send + Sync + 'static {
    const ALG: hash::HashAlgorithm;
}

impl HashAlgTag for sha2::Sha256 {
    const ALG: hash::HashAlgorithm = hash::HashAlgorithm::SHA256;
}

impl HashAlgTag for sha2::Sha384 {
    const ALG: hash::HashAlgorithm = hash::HashAlgorithm::SHA384;
}

struct DigestHash<D>(PhantomData<fn() -> D>);
struct DigestContext<D>(D);

impl<D: HashAlgTag> hash::Hash for DigestHash<D> {
    fn start(&self) -> Box<dyn hash::Context> {
        Box::new(DigestContext(D::new()))
    }

    fn hash(&self, data: &[u8]) -> hash::Output {
        hash::Output::new(&D::digest(data))
    }

    fn output_len(&self) -> usize {
        <D as OutputSizeUser>::output_size()
    }

    fn algorithm(&self) -> hash::HashAlgorithm {
        D::ALG
    }
}

impl<D: HashAlgTag> hash::Context for DigestContext<D> {
    fn fork_finish(&self) -> hash::Output {
        hash::Output::new(&self.0.clone().finalize())
    }

    fn fork(&self) -> Box<dyn hash::Context> {
        Box::new(DigestContext(self.0.clone()))
    }

    fn finish(self: Box<Self>) -> hash::Output {
        hash::Output::new(&self.0.finalize())
    }

    fn update(&mut self, data: &[u8]) {
        self.0.update(data);
    }
}

const HASH_SHA256: &dyn hash::Hash = &DigestHash::<sha2::Sha256>(PhantomData);
const HASH_SHA384: &dyn hash::Hash = &DigestHash::<sha2::Sha384>(PhantomData);

macro_rules! impl_hmac {
    ($const_name:ident, $alg_ty:ident, $key_ty:ident, $digest:ty) => {
        struct $alg_ty;
        struct $key_ty(hmac::Hmac<$digest>);

        impl rustls::crypto::hmac::Hmac for $alg_ty {
            fn with_key(&self, key: &[u8]) -> Box<dyn rustls::crypto::hmac::Key> {
                Box::new($key_ty(
                    <hmac::Hmac<$digest> as Mac>::new_from_slice(key)
                        .expect("HMAC accepts keys of any length"),
                ))
            }

            fn hash_output_len(&self) -> usize {
                <$digest as OutputSizeUser>::output_size()
            }
        }

        impl rustls::crypto::hmac::Key for $key_ty {
            fn sign_concat(
                &self,
                first: &[u8],
                middle: &[&[u8]],
                last: &[u8],
            ) -> rustls::crypto::hmac::Tag {
                let mut ctx = self.0.clone();
                ctx.update(first);
                for chunk in middle {
                    ctx.update(chunk);
                }
                ctx.update(last);
                rustls::crypto::hmac::Tag::new(&ctx.finalize().into_bytes())
            }

            fn tag_len(&self) -> usize {
                <$digest as OutputSizeUser>::output_size()
            }
        }

        const $const_name: &dyn rustls::crypto::hmac::Hmac = &$alg_ty;
    };
}

impl_hmac!(HMAC_SHA256, HmacSha256, HmacSha256Key, sha2::Sha256);
impl_hmac!(HMAC_SHA384, HmacSha384, HmacSha384Key, sha2::Sha384);

// =========================================================================
// AEAD (TLS 1.3 and TLS 1.2)
// =========================================================================

const AEAD_TAG_LEN: usize = 16;
const TLS12_GCM_FIXED_IV_LEN: usize = 4;
const TLS12_GCM_EXPLICIT_NONCE_LEN: usize = 8;
const TLS12_GCM_OVERHEAD: usize = TLS12_GCM_EXPLICIT_NONCE_LEN + AEAD_TAG_LEN;

struct EncryptBufferAdapter<'a>(&'a mut PrefixedPayload);

impl AsRef<[u8]> for EncryptBufferAdapter<'_> {
    fn as_ref(&self) -> &[u8] {
        self.0.as_ref()
    }
}

impl AsMut<[u8]> for EncryptBufferAdapter<'_> {
    fn as_mut(&mut self) -> &mut [u8] {
        self.0.as_mut()
    }
}

impl Buffer for EncryptBufferAdapter<'_> {
    fn extend_from_slice(&mut self, other: &[u8]) -> aead::Result<()> {
        self.0.extend_from_slice(other);
        Ok(())
    }

    fn truncate(&mut self, len: usize) {
        self.0.truncate(len);
    }
}

struct DecryptBufferAdapter<'a, 'p>(&'a mut BorrowedPayload<'p>);

impl AsRef<[u8]> for DecryptBufferAdapter<'_, '_> {
    fn as_ref(&self) -> &[u8] {
        self.0
    }
}

impl AsMut<[u8]> for DecryptBufferAdapter<'_, '_> {
    fn as_mut(&mut self) -> &mut [u8] {
        self.0
    }
}

impl Buffer for DecryptBufferAdapter<'_, '_> {
    fn extend_from_slice(&mut self, _: &[u8]) -> aead::Result<()> {
        Err(aead::Error)
    }

    fn truncate(&mut self, len: usize) {
        self.0.truncate(len);
    }
}

trait AeadCipherKind: AeadInPlace + KeyInit + Send + Sync + 'static
where
    aead::Nonce<Self>: From<[u8; NONCE_LEN]>,
{
    fn traffic_secrets(key: AeadKey, iv: Iv) -> ConnectionTrafficSecrets;
}

impl AeadCipherKind for aes_gcm::Aes128Gcm {
    fn traffic_secrets(key: AeadKey, iv: Iv) -> ConnectionTrafficSecrets {
        ConnectionTrafficSecrets::Aes128Gcm { key, iv }
    }
}

impl AeadCipherKind for aes_gcm::Aes256Gcm {
    fn traffic_secrets(key: AeadKey, iv: Iv) -> ConnectionTrafficSecrets {
        ConnectionTrafficSecrets::Aes256Gcm { key, iv }
    }
}

impl AeadCipherKind for chacha20poly1305::ChaCha20Poly1305 {
    fn traffic_secrets(key: AeadKey, iv: Iv) -> ConnectionTrafficSecrets {
        ConnectionTrafficSecrets::Chacha20Poly1305 { key, iv }
    }
}

struct Tls13Aead<C>(PhantomData<fn() -> C>);
struct Tls13Cipher<C>(C, Iv);

impl<C> Tls13AeadAlgorithm for Tls13Aead<C>
where
    C: AeadCipherKind,
    aead::Nonce<C>: From<[u8; NONCE_LEN]>,
{
    fn encrypter(&self, key: AeadKey, iv: Iv) -> Box<dyn MessageEncrypter> {
        Box::new(Tls13Cipher(
            C::new_from_slice(key.as_ref()).expect("rustls guarantees matching key length"),
            iv,
        ))
    }

    fn decrypter(&self, key: AeadKey, iv: Iv) -> Box<dyn MessageDecrypter> {
        Box::new(Tls13Cipher(
            C::new_from_slice(key.as_ref()).expect("rustls guarantees matching key length"),
            iv,
        ))
    }

    fn key_len(&self) -> usize {
        <C as KeySizeUser>::key_size()
    }

    fn extract_keys(
        &self,
        key: AeadKey,
        iv: Iv,
    ) -> Result<ConnectionTrafficSecrets, UnsupportedOperationError> {
        Ok(C::traffic_secrets(key, iv))
    }
}

impl<C> MessageEncrypter for Tls13Cipher<C>
where
    C: AeadCipherKind,
    aead::Nonce<C>: From<[u8; NONCE_LEN]>,
{
    fn encrypt(
        &mut self,
        m: OutboundPlainMessage<'_>,
        seq: u64,
    ) -> Result<OutboundOpaqueMessage, rustls::Error> {
        let total_len = self.encrypted_payload_len(m.payload.len());
        let mut payload = PrefixedPayload::with_capacity(total_len);
        payload.extend_from_chunks(&m.payload);
        payload.extend_from_slice(&m.typ.to_array());

        let nonce: aead::Nonce<C> = cipher::Nonce::new(&self.1, seq).0.into();
        let aad = cipher::make_tls13_aad(total_len);
        self.0
            .encrypt_in_place(&nonce, &aad, &mut EncryptBufferAdapter(&mut payload))
            .map_err(|_| rustls::Error::EncryptError)?;

        Ok(OutboundOpaqueMessage::new(
            ContentType::ApplicationData,
            ProtocolVersion::TLSv1_2,
            payload,
        ))
    }

    fn encrypted_payload_len(&self, payload_len: usize) -> usize {
        payload_len + 1 + AEAD_TAG_LEN
    }
}

impl<C> MessageDecrypter for Tls13Cipher<C>
where
    C: AeadCipherKind,
    aead::Nonce<C>: From<[u8; NONCE_LEN]>,
{
    fn decrypt<'a>(
        &mut self,
        mut m: InboundOpaqueMessage<'a>,
        seq: u64,
    ) -> Result<InboundPlainMessage<'a>, rustls::Error> {
        if m.payload.len() < AEAD_TAG_LEN {
            return Err(rustls::Error::DecryptError);
        }
        let nonce: aead::Nonce<C> = cipher::Nonce::new(&self.1, seq).0.into();
        let aad = cipher::make_tls13_aad(m.payload.len());
        self.0
            .decrypt_in_place(&nonce, &aad, &mut DecryptBufferAdapter(&mut m.payload))
            .map_err(|_| rustls::Error::DecryptError)?;

        m.into_tls13_unpadded_message()
    }
}

struct Tls12Gcm<C>(PhantomData<fn() -> C>);
struct Tls12GcmEncrypter<C>(C, [u8; NONCE_LEN]);
struct Tls12GcmDecrypter<C>(C, [u8; TLS12_GCM_FIXED_IV_LEN]);

impl<C> Tls12AeadAlgorithm for Tls12Gcm<C>
where
    C: AeadCipherKind,
    aead::Nonce<C>: From<[u8; NONCE_LEN]>,
{
    fn encrypter(
        &self,
        key: AeadKey,
        write_iv: &[u8],
        explicit: &[u8],
    ) -> Box<dyn MessageEncrypter> {
        let mut iv = [0u8; NONCE_LEN];
        iv[..TLS12_GCM_FIXED_IV_LEN].copy_from_slice(write_iv);
        iv[TLS12_GCM_FIXED_IV_LEN..].copy_from_slice(explicit);
        Box::new(Tls12GcmEncrypter(
            C::new_from_slice(key.as_ref()).expect("rustls guarantees matching key length"),
            iv,
        ))
    }

    fn decrypter(&self, dec_key: AeadKey, dec_iv: &[u8]) -> Box<dyn MessageDecrypter> {
        let fixed_iv: [u8; TLS12_GCM_FIXED_IV_LEN] = dec_iv
            .try_into()
            .expect("rustls guarantees 4-byte TLS 1.2 GCM fixed IV");
        Box::new(Tls12GcmDecrypter(
            C::new_from_slice(dec_key.as_ref()).expect("rustls guarantees matching key length"),
            fixed_iv,
        ))
    }

    fn key_block_shape(&self) -> KeyBlockShape {
        KeyBlockShape {
            enc_key_len: <C as KeySizeUser>::key_size(),
            fixed_iv_len: TLS12_GCM_FIXED_IV_LEN,
            explicit_nonce_len: TLS12_GCM_EXPLICIT_NONCE_LEN,
        }
    }

    fn extract_keys(
        &self,
        key: AeadKey,
        iv: &[u8],
        explicit: &[u8],
    ) -> Result<ConnectionTrafficSecrets, UnsupportedOperationError> {
        if iv.len() != TLS12_GCM_FIXED_IV_LEN || explicit.len() != TLS12_GCM_EXPLICIT_NONCE_LEN {
            return Err(UnsupportedOperationError);
        }
        let mut full_iv = [0u8; NONCE_LEN];
        full_iv[..TLS12_GCM_FIXED_IV_LEN].copy_from_slice(iv);
        full_iv[TLS12_GCM_FIXED_IV_LEN..].copy_from_slice(explicit);
        Ok(C::traffic_secrets(key, Iv::new(full_iv)))
    }
}

impl<C> MessageEncrypter for Tls12GcmEncrypter<C>
where
    C: AeadCipherKind,
    aead::Nonce<C>: From<[u8; NONCE_LEN]>,
{
    fn encrypt(
        &mut self,
        m: OutboundPlainMessage<'_>,
        seq: u64,
    ) -> Result<OutboundOpaqueMessage, rustls::Error> {
        let total_len = self.encrypted_payload_len(m.payload.len());
        let mut payload = PrefixedPayload::with_capacity(total_len);

        let nonce = cipher::Nonce::new(&self.1.into(), seq).0;
        let aad = cipher::make_tls12_aad(seq, m.typ, m.version, m.payload.len());
        payload.extend_from_slice(&nonce[TLS12_GCM_FIXED_IV_LEN..]);
        payload.extend_from_chunks(&m.payload);

        let tag = self
            .0
            .encrypt_in_place_detached(
                &nonce.into(),
                &aad,
                &mut payload.as_mut()[TLS12_GCM_EXPLICIT_NONCE_LEN..],
            )
            .map_err(|_| rustls::Error::EncryptError)?;
        payload.extend_from_slice(tag.as_ref());

        Ok(OutboundOpaqueMessage::new(m.typ, m.version, payload))
    }

    fn encrypted_payload_len(&self, payload_len: usize) -> usize {
        payload_len + TLS12_GCM_OVERHEAD
    }
}

impl<C> MessageDecrypter for Tls12GcmDecrypter<C>
where
    C: AeadCipherKind,
    aead::Nonce<C>: From<[u8; NONCE_LEN]>,
{
    fn decrypt<'a>(
        &mut self,
        mut m: InboundOpaqueMessage<'a>,
        seq: u64,
    ) -> Result<InboundPlainMessage<'a>, rustls::Error> {
        if m.payload.len() < TLS12_GCM_OVERHEAD {
            return Err(rustls::Error::DecryptError);
        }

        let mut nonce = [0u8; NONCE_LEN];
        nonce[..TLS12_GCM_FIXED_IV_LEN].copy_from_slice(&self.1);
        nonce[TLS12_GCM_FIXED_IV_LEN..].copy_from_slice(&m.payload[..TLS12_GCM_EXPLICIT_NONCE_LEN]);

        let plaintext_len = m.payload.len() - TLS12_GCM_OVERHEAD;
        let aad = cipher::make_tls12_aad(seq, m.typ, m.version, plaintext_len);

        let ct_and_tag = &mut m.payload[TLS12_GCM_EXPLICIT_NONCE_LEN..];
        let (msg, tag_bytes) = ct_and_tag.split_at_mut(plaintext_len);
        let tag = aead::Tag::<C>::from_slice(tag_bytes);
        self.0
            .decrypt_in_place_detached(&nonce.into(), &aad, msg, tag)
            .map_err(|_| rustls::Error::DecryptError)?;

        m.payload.copy_within(
            TLS12_GCM_EXPLICIT_NONCE_LEN..TLS12_GCM_EXPLICIT_NONCE_LEN + plaintext_len,
            0,
        );
        m.payload.truncate(plaintext_len);
        Ok(m.into_plain_message())
    }
}

struct Tls12ChaCha20Poly1305;
struct Tls12ChaCha20Cipher(chacha20poly1305::ChaCha20Poly1305, Iv);

impl Tls12AeadAlgorithm for Tls12ChaCha20Poly1305 {
    fn encrypter(&self, key: AeadKey, iv: &[u8], _explicit: &[u8]) -> Box<dyn MessageEncrypter> {
        Box::new(Tls12ChaCha20Cipher(
            chacha20poly1305::ChaCha20Poly1305::new_from_slice(key.as_ref())
                .expect("rustls guarantees 32-byte ChaCha20 key"),
            Iv::copy(iv),
        ))
    }

    fn decrypter(&self, key: AeadKey, iv: &[u8]) -> Box<dyn MessageDecrypter> {
        Box::new(Tls12ChaCha20Cipher(
            chacha20poly1305::ChaCha20Poly1305::new_from_slice(key.as_ref())
                .expect("rustls guarantees 32-byte ChaCha20 key"),
            Iv::copy(iv),
        ))
    }

    fn key_block_shape(&self) -> KeyBlockShape {
        KeyBlockShape {
            enc_key_len: <chacha20poly1305::ChaCha20Poly1305 as KeySizeUser>::key_size(),
            fixed_iv_len: NONCE_LEN,
            explicit_nonce_len: 0,
        }
    }

    fn extract_keys(
        &self,
        key: AeadKey,
        iv: &[u8],
        _explicit: &[u8],
    ) -> Result<ConnectionTrafficSecrets, UnsupportedOperationError> {
        let iv_arr: [u8; NONCE_LEN] = iv.try_into().map_err(|_| UnsupportedOperationError)?;
        Ok(ConnectionTrafficSecrets::Chacha20Poly1305 {
            key,
            iv: Iv::new(iv_arr),
        })
    }
}

impl MessageEncrypter for Tls12ChaCha20Cipher {
    fn encrypt(
        &mut self,
        m: OutboundPlainMessage<'_>,
        seq: u64,
    ) -> Result<OutboundOpaqueMessage, rustls::Error> {
        let total_len = self.encrypted_payload_len(m.payload.len());
        let mut payload = PrefixedPayload::with_capacity(total_len);
        payload.extend_from_chunks(&m.payload);

        let nonce: chacha20poly1305::Nonce = cipher::Nonce::new(&self.1, seq).0.into();
        let aad = cipher::make_tls12_aad(seq, m.typ, m.version, m.payload.len());
        self.0
            .encrypt_in_place(&nonce, &aad, &mut EncryptBufferAdapter(&mut payload))
            .map_err(|_| rustls::Error::EncryptError)?;

        Ok(OutboundOpaqueMessage::new(m.typ, m.version, payload))
    }

    fn encrypted_payload_len(&self, payload_len: usize) -> usize {
        payload_len + AEAD_TAG_LEN
    }
}

impl MessageDecrypter for Tls12ChaCha20Cipher {
    fn decrypt<'a>(
        &mut self,
        mut m: InboundOpaqueMessage<'a>,
        seq: u64,
    ) -> Result<InboundPlainMessage<'a>, rustls::Error> {
        if m.payload.len() < AEAD_TAG_LEN {
            return Err(rustls::Error::DecryptError);
        }
        let plaintext_len = m.payload.len() - AEAD_TAG_LEN;
        let nonce: chacha20poly1305::Nonce = cipher::Nonce::new(&self.1, seq).0.into();
        let aad = cipher::make_tls12_aad(seq, m.typ, m.version, plaintext_len);
        self.0
            .decrypt_in_place(&nonce, &aad, &mut DecryptBufferAdapter(&mut m.payload))
            .map_err(|_| rustls::Error::DecryptError)?;

        Ok(m.into_plain_message())
    }
}

// =========================================================================
// Key exchange (X25519, secp256r1, secp384r1)
// =========================================================================

#[derive(Debug)]
struct X25519;

struct X25519KeyExchange {
    priv_key: x25519_dalek::EphemeralSecret,
    pub_key: x25519_dalek::PublicKey,
}

impl SupportedKxGroup for X25519 {
    fn name(&self) -> NamedGroup {
        NamedGroup::X25519
    }

    fn start(&self) -> Result<Box<dyn ActiveKeyExchange>, rustls::Error> {
        let priv_key = x25519_dalek::EphemeralSecret::random_from_rng(OsRng);
        let pub_key = (&priv_key).into();
        Ok(Box::new(X25519KeyExchange { priv_key, pub_key }))
    }
}

impl ActiveKeyExchange for X25519KeyExchange {
    fn complete(self: Box<Self>, peer: &[u8]) -> Result<SharedSecret, rustls::Error> {
        let peer_bytes: [u8; 32] = peer
            .try_into()
            .map_err(|_| rustls::Error::from(PeerMisbehaved::InvalidKeyShare))?;
        let shared = self.priv_key.diffie_hellman(&peer_bytes.into());
        if !shared.was_contributory() {
            return Err(PeerMisbehaved::InvalidKeyShare.into());
        }
        Ok(SharedSecret::from(shared.as_bytes().as_slice()))
    }

    fn pub_key(&self) -> &[u8] {
        self.pub_key.as_bytes()
    }

    fn group(&self) -> NamedGroup {
        NamedGroup::X25519
    }
}

macro_rules! impl_nist_kx {
    ($group_ty:ident, $kx_ty:ident, $named:expr, $secret:ty, $pubkey:ty, $uncompressed_len:expr) => {
        #[derive(Debug)]
        struct $group_ty;

        struct $kx_ty {
            priv_key: $secret,
            pub_key: Box<[u8]>,
        }

        impl SupportedKxGroup for $group_ty {
            fn name(&self) -> NamedGroup {
                $named
            }

            fn start(&self) -> Result<Box<dyn ActiveKeyExchange>, rustls::Error> {
                let priv_key = <$secret>::random(&mut OsRng);
                let pub_key: $pubkey = (&priv_key).into();
                Ok(Box::new($kx_ty {
                    priv_key,
                    pub_key: pub_key.to_sec1_bytes(),
                }))
            }
        }

        impl ActiveKeyExchange for $kx_ty {
            fn complete(self: Box<Self>, peer: &[u8]) -> Result<SharedSecret, rustls::Error> {
                // RFC 8446 §4.2.8.2 / RFC 8422 §5.4.1 mandate uncompressed SEC1 points (`0x04 || X || Y`).
                if peer.len() != $uncompressed_len || peer.first() != Some(&0x04) {
                    return Err(PeerMisbehaved::InvalidKeyShare.into());
                }
                let their_pub = <$pubkey>::from_sec1_bytes(peer)
                    .map_err(|_| rustls::Error::from(PeerMisbehaved::InvalidKeyShare))?;
                let shared = self.priv_key.diffie_hellman(&their_pub);
                Ok(SharedSecret::from(shared.raw_secret_bytes().as_slice()))
            }

            fn pub_key(&self) -> &[u8] {
                &self.pub_key
            }

            fn group(&self) -> NamedGroup {
                $named
            }
        }
    };
}

impl_nist_kx!(
    SecP256R1,
    SecP256R1KeyExchange,
    NamedGroup::secp256r1,
    p256::ecdh::EphemeralSecret,
    p256::PublicKey,
    65
);
impl_nist_kx!(
    SecP384R1,
    SecP384R1KeyExchange,
    NamedGroup::secp384r1,
    p384::ecdh::EphemeralSecret,
    p384::PublicKey,
    97
);

const ALL_KX_GROUPS: &[&dyn SupportedKxGroup] = &[&X25519, &SecP256R1, &SecP384R1];

// =========================================================================
// WebPKI signature verification (ECDSA, Ed25519, RSA via rsa 0.10)
// =========================================================================

macro_rules! impl_ecdsa_verifier {
    ($const_name:ident, $ty:ident, $pk_alg:expr, $sig_alg:expr, $vk:ty, $sig:ty, $hash:ty) => {
        #[derive(Debug)]
        struct $ty;

        impl SignatureVerificationAlgorithm for $ty {
            fn public_key_alg_id(&self) -> AlgorithmIdentifier {
                $pk_alg
            }

            fn signature_alg_id(&self) -> AlgorithmIdentifier {
                $sig_alg
            }

            fn verify_signature(
                &self,
                public_key: &[u8],
                message: &[u8],
                signature: &[u8],
            ) -> Result<(), InvalidSignature> {
                let sig = <$sig>::from_der(signature).map_err(|_| InvalidSignature)?;
                let vk = <$vk>::from_sec1_bytes(public_key).map_err(|_| InvalidSignature)?;
                let digest = <$hash>::digest(message);
                vk.verify_prehash(&digest, &sig)
                    .map_err(|_| InvalidSignature)
            }
        }

        const $const_name: &dyn SignatureVerificationAlgorithm = &$ty;
    };
}

impl_ecdsa_verifier!(
    ECDSA_P256_SHA256,
    EcdsaP256Sha256Verify,
    alg_id::ECDSA_P256,
    alg_id::ECDSA_SHA256,
    p256::ecdsa::VerifyingKey,
    p256::ecdsa::Signature,
    sha2::Sha256
);
impl_ecdsa_verifier!(
    ECDSA_P256_SHA384,
    EcdsaP256Sha384Verify,
    alg_id::ECDSA_P256,
    alg_id::ECDSA_SHA384,
    p256::ecdsa::VerifyingKey,
    p256::ecdsa::Signature,
    sha2::Sha384
);
impl_ecdsa_verifier!(
    ECDSA_P384_SHA256,
    EcdsaP384Sha256Verify,
    alg_id::ECDSA_P384,
    alg_id::ECDSA_SHA256,
    p384::ecdsa::VerifyingKey,
    p384::ecdsa::Signature,
    sha2::Sha256
);
impl_ecdsa_verifier!(
    ECDSA_P384_SHA384,
    EcdsaP384Sha384Verify,
    alg_id::ECDSA_P384,
    alg_id::ECDSA_SHA384,
    p384::ecdsa::VerifyingKey,
    p384::ecdsa::Signature,
    sha2::Sha384
);

#[derive(Debug)]
struct Ed25519Verify;

impl SignatureVerificationAlgorithm for Ed25519Verify {
    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ED25519
    }

    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ED25519
    }

    fn verify_signature(
        &self,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), InvalidSignature> {
        let pk_bytes: &[u8; 32] = public_key.try_into().map_err(|_| InvalidSignature)?;
        let sig = ed25519_dalek::Signature::from_slice(signature).map_err(|_| InvalidSignature)?;
        ed25519_dalek::VerifyingKey::from_bytes(pk_bytes)
            .map_err(|_| InvalidSignature)?
            .verify_strict(message, &sig)
            .map_err(|_| InvalidSignature)
    }
}

const ED25519: &dyn SignatureVerificationAlgorithm = &Ed25519Verify;

macro_rules! impl_rsa_verifier {
    ($const_name:ident, $ty:ident, $sig_alg:expr, $method:ident, $hash:ty) => {
        #[derive(Debug)]
        struct $ty;

        impl SignatureVerificationAlgorithm for $ty {
            fn public_key_alg_id(&self) -> AlgorithmIdentifier {
                alg_id::RSA_ENCRYPTION
            }

            fn signature_alg_id(&self) -> AlgorithmIdentifier {
                $sig_alg
            }

            fn verify_signature(
                &self,
                public_key: &[u8],
                message: &[u8],
                signature: &[u8],
            ) -> Result<(), InvalidSignature> {
                let pk =
                    rsa::PublicKey::from_pkcs1_der(public_key).map_err(|_| InvalidSignature)?;
                // Enforce WebPKI >= 2048-bit RSA modulus floor (matching ring/aws-lc-rs).
                if pk.n().bit_width() < 2048 {
                    return Err(InvalidSignature);
                }
                pk.$method::<$hash>(message, signature)
                    .map_err(|_| InvalidSignature)
            }
        }

        const $const_name: &dyn SignatureVerificationAlgorithm = &$ty;
    };
}

impl_rsa_verifier!(
    RSA_PKCS1_SHA256,
    RsaPkcs1Sha256Verify,
    alg_id::RSA_PKCS1_SHA256,
    pkcs1v15_verify,
    rsa::sha2::Sha256
);
impl_rsa_verifier!(
    RSA_PKCS1_SHA384,
    RsaPkcs1Sha384Verify,
    alg_id::RSA_PKCS1_SHA384,
    pkcs1v15_verify,
    rsa::sha2::Sha384
);
impl_rsa_verifier!(
    RSA_PKCS1_SHA512,
    RsaPkcs1Sha512Verify,
    alg_id::RSA_PKCS1_SHA512,
    pkcs1v15_verify,
    rsa::sha2::Sha512
);
impl_rsa_verifier!(
    RSA_PSS_SHA256,
    RsaPssSha256Verify,
    alg_id::RSA_PSS_SHA256,
    pss_verify,
    rsa::sha2::Sha256
);
impl_rsa_verifier!(
    RSA_PSS_SHA384,
    RsaPssSha384Verify,
    alg_id::RSA_PSS_SHA384,
    pss_verify,
    rsa::sha2::Sha384
);
impl_rsa_verifier!(
    RSA_PSS_SHA512,
    RsaPssSha512Verify,
    alg_id::RSA_PSS_SHA512,
    pss_verify,
    rsa::sha2::Sha512
);

const VERIFY_ALGORITHMS: WebPkiSupportedAlgorithms = WebPkiSupportedAlgorithms {
    all: &[
        ECDSA_P256_SHA256,
        ECDSA_P256_SHA384,
        ECDSA_P384_SHA256,
        ECDSA_P384_SHA384,
        ED25519,
        RSA_PKCS1_SHA256,
        RSA_PKCS1_SHA384,
        RSA_PKCS1_SHA512,
        RSA_PSS_SHA256,
        RSA_PSS_SHA384,
        RSA_PSS_SHA512,
    ],
    mapping: &[
        (
            SignatureScheme::ECDSA_NISTP384_SHA384,
            &[ECDSA_P384_SHA384, ECDSA_P256_SHA384],
        ),
        (
            SignatureScheme::ECDSA_NISTP256_SHA256,
            &[ECDSA_P256_SHA256, ECDSA_P384_SHA256],
        ),
        (SignatureScheme::ED25519, &[ED25519]),
        (SignatureScheme::RSA_PKCS1_SHA256, &[RSA_PKCS1_SHA256]),
        (SignatureScheme::RSA_PKCS1_SHA384, &[RSA_PKCS1_SHA384]),
        (SignatureScheme::RSA_PKCS1_SHA512, &[RSA_PKCS1_SHA512]),
        (SignatureScheme::RSA_PSS_SHA256, &[RSA_PSS_SHA256]),
        (SignatureScheme::RSA_PSS_SHA384, &[RSA_PSS_SHA384]),
        (SignatureScheme::RSA_PSS_SHA512, &[RSA_PSS_SHA512]),
    ],
};

// =========================================================================
// Server/client private key signing (RSA via rsa 0.10, ECDSA, Ed25519)
// =========================================================================

fn load_any_private_key(der: &PrivateKeyDer<'_>) -> Result<Arc<dyn SigningKey>, rustls::Error> {
    let rsa_err = match RsaSigningKey::try_from(der) {
        Ok(key) => return Ok(Arc::new(key)),
        Err(e) => e,
    };
    let p256_err = match EcdsaSigningKeyP256::try_from(der) {
        Ok(key) => return Ok(Arc::new(key)),
        Err(e) => e,
    };
    let p384_err = match EcdsaSigningKeyP384::try_from(der) {
        Ok(key) => return Ok(Arc::new(key)),
        Err(e) => e,
    };
    let ed_err = match Ed25519SigningKey::try_from(der) {
        Ok(key) => return Ok(Arc::new(key)),
        Err(e) => e,
    };
    Err(rustls::Error::General(format!(
        "unsupported or invalid TLS private key (rsa: {rsa_err}; p256: {p256_err}; p384: {p384_err}; ed25519: {ed_err})"
    )))
}

const ALL_RSA_SCHEMES: &[SignatureScheme] = &[
    SignatureScheme::RSA_PSS_SHA512,
    SignatureScheme::RSA_PSS_SHA384,
    SignatureScheme::RSA_PSS_SHA256,
    SignatureScheme::RSA_PKCS1_SHA512,
    SignatureScheme::RSA_PKCS1_SHA384,
    SignatureScheme::RSA_PKCS1_SHA256,
];

struct RsaSigningKey(Arc<rsa::PrivateKey>);

impl fmt::Debug for RsaSigningKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RsaSigningKey").finish_non_exhaustive()
    }
}

impl TryFrom<&PrivateKeyDer<'_>> for RsaSigningKey {
    type Error = rustls::Error;

    fn try_from(value: &PrivateKeyDer<'_>) -> Result<Self, Self::Error> {
        let key = match value {
            PrivateKeyDer::Pkcs8(der) => rsa::PrivateKey::from_pkcs8_der(der.secret_pkcs8_der())
                .map_err(|e| rustls::Error::General(format!("invalid PKCS#8 RSA key: {e}")))?,
            PrivateKeyDer::Pkcs1(der) => rsa::PrivateKey::from_pkcs1_der(der.secret_pkcs1_der())
                .map_err(|e| rustls::Error::General(format!("invalid PKCS#1 RSA key: {e}")))?,
            PrivateKeyDer::Sec1(_) => {
                return Err(rustls::Error::General(
                    "RSA does not support SEC1 keys".into(),
                ));
            }
            _ => {
                return Err(rustls::Error::General(
                    "unsupported private key format".into(),
                ));
            }
        };
        Ok(Self(Arc::new(key)))
    }
}

struct RsaSigner {
    key: Arc<rsa::PrivateKey>,
    scheme: SignatureScheme,
}

impl fmt::Debug for RsaSigner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RsaSigner")
            .field("scheme", &self.scheme)
            .finish_non_exhaustive()
    }
}

impl Signer for RsaSigner {
    fn sign(&self, message: &[u8]) -> Result<Vec<u8>, rustls::Error> {
        let res = match self.scheme {
            SignatureScheme::RSA_PSS_SHA512 => self.key.pss_sign::<rsa::sha2::Sha512>(message),
            SignatureScheme::RSA_PSS_SHA384 => self.key.pss_sign::<rsa::sha2::Sha384>(message),
            SignatureScheme::RSA_PSS_SHA256 => self.key.pss_sign::<rsa::sha2::Sha256>(message),
            SignatureScheme::RSA_PKCS1_SHA512 => {
                self.key.pkcs1v15_sign::<rsa::sha2::Sha512>(message)
            }
            SignatureScheme::RSA_PKCS1_SHA384 => {
                self.key.pkcs1v15_sign::<rsa::sha2::Sha384>(message)
            }
            SignatureScheme::RSA_PKCS1_SHA256 => {
                self.key.pkcs1v15_sign::<rsa::sha2::Sha256>(message)
            }
            _ => {
                return Err(rustls::Error::General(
                    "unsupported RSA signature scheme".into(),
                ));
            }
        };
        res.map_err(|_| rustls::Error::General("RSA signing failed".into()))
    }

    fn scheme(&self) -> SignatureScheme {
        self.scheme
    }
}

impl SigningKey for RsaSigningKey {
    fn choose_scheme(&self, offered: &[SignatureScheme]) -> Option<Box<dyn Signer>> {
        let &scheme = ALL_RSA_SCHEMES.iter().find(|s| offered.contains(s))?;
        Some(Box::new(RsaSigner {
            key: Arc::clone(&self.0),
            scheme,
        }))
    }

    fn algorithm(&self) -> SignatureAlgorithm {
        SignatureAlgorithm::RSA
    }
}

struct RandomizedSignerAdapter<S, K> {
    key: Arc<K>,
    scheme: SignatureScheme,
    _sig: PhantomData<fn() -> S>,
}

impl<S, K> fmt::Debug for RandomizedSignerAdapter<S, K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RandomizedSignerAdapter")
            .field("scheme", &self.scheme)
            .finish_non_exhaustive()
    }
}

impl<S, K> Signer for RandomizedSignerAdapter<S, K>
where
    S: SignatureEncoding + Send + Sync + 'static,
    K: RandomizedSigner<S> + Send + Sync + 'static,
{
    fn sign(&self, message: &[u8]) -> Result<Vec<u8>, rustls::Error> {
        self.key
            .try_sign_with_rng(&mut OsRng, message)
            .map(|sig| sig.to_vec())
            .map_err(|_| rustls::Error::General("ECDSA signing failed".into()))
    }

    fn scheme(&self) -> SignatureScheme {
        self.scheme
    }
}

macro_rules! impl_ecdsa_signing_key {
    ($ty:ident, $scheme:expr, $curve:ty, $secret:ty, $key:ty, $sig:ty) => {
        struct $ty {
            key: Arc<$key>,
        }

        impl fmt::Debug for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct(stringify!($ty)).finish_non_exhaustive()
            }
        }

        impl TryFrom<&PrivateKeyDer<'_>> for $ty {
            type Error = rustls::Error;

            fn try_from(value: &PrivateKeyDer<'_>) -> Result<Self, Self::Error> {
                let key = match value {
                    PrivateKeyDer::Pkcs8(der) => <$key>::from_pkcs8_der(der.secret_pkcs8_der())
                        .map_err(|e| {
                            rustls::Error::General(format!("invalid PKCS#8 ECDSA key: {e}"))
                        })?,
                    PrivateKeyDer::Sec1(sec1) => {
                        let ec = EcPrivateKey::try_from(sec1.secret_sec1_der()).map_err(|e| {
                            rustls::Error::General(format!("invalid SEC1 ECDSA key: {e}"))
                        })?;
                        if let Some(params) = ec.parameters
                            && params.named_curve() != Some(<$curve as AssociatedOid>::OID)
                        {
                            return Err(rustls::Error::General("SEC1 ECDSA curve mismatch".into()));
                        }
                        let secret = <$secret>::try_from(ec).map_err(|e| {
                            rustls::Error::General(format!("invalid SEC1 ECDSA key: {e}"))
                        })?;
                        <$key>::from(&secret)
                    }
                    PrivateKeyDer::Pkcs1(_) => {
                        return Err(rustls::Error::General(
                            "ECDSA does not support PKCS#1 keys".into(),
                        ));
                    }
                    _ => {
                        return Err(rustls::Error::General(
                            "unsupported private key format".into(),
                        ));
                    }
                };
                Ok(Self { key: Arc::new(key) })
            }
        }

        impl SigningKey for $ty {
            fn choose_scheme(&self, offered: &[SignatureScheme]) -> Option<Box<dyn Signer>> {
                if offered.contains(&$scheme) {
                    Some(Box::new(RandomizedSignerAdapter::<$sig, $key> {
                        key: Arc::clone(&self.key),
                        scheme: $scheme,
                        _sig: PhantomData,
                    }))
                } else {
                    None
                }
            }

            fn algorithm(&self) -> SignatureAlgorithm {
                SignatureAlgorithm::ECDSA
            }
        }
    };
}

impl_ecdsa_signing_key!(
    EcdsaSigningKeyP256,
    SignatureScheme::ECDSA_NISTP256_SHA256,
    p256::NistP256,
    p256::SecretKey,
    p256::ecdsa::SigningKey,
    p256::ecdsa::DerSignature
);
impl_ecdsa_signing_key!(
    EcdsaSigningKeyP384,
    SignatureScheme::ECDSA_NISTP384_SHA384,
    p384::NistP384,
    p384::SecretKey,
    p384::ecdsa::SigningKey,
    p384::ecdsa::DerSignature
);

struct Ed25519SigningKey {
    key: Arc<ed25519_dalek::SigningKey>,
}

impl fmt::Debug for Ed25519SigningKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ed25519SigningKey").finish_non_exhaustive()
    }
}

struct Ed25519Signer {
    key: Arc<ed25519_dalek::SigningKey>,
}

impl fmt::Debug for Ed25519Signer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ed25519Signer").finish_non_exhaustive()
    }
}

impl Signer for Ed25519Signer {
    fn sign(&self, message: &[u8]) -> Result<Vec<u8>, rustls::Error> {
        let sig: ed25519_dalek::Signature = self
            .key
            .try_sign(message)
            .map_err(|_| rustls::Error::General("Ed25519 signing failed".into()))?;
        Ok(sig.to_bytes().to_vec())
    }

    fn scheme(&self) -> SignatureScheme {
        SignatureScheme::ED25519
    }
}

impl TryFrom<&PrivateKeyDer<'_>> for Ed25519SigningKey {
    type Error = rustls::Error;

    fn try_from(value: &PrivateKeyDer<'_>) -> Result<Self, Self::Error> {
        let key = match value {
            PrivateKeyDer::Pkcs8(der) => {
                ed25519_dalek::SigningKey::from_pkcs8_der(der.secret_pkcs8_der()).map_err(|e| {
                    rustls::Error::General(format!("invalid PKCS#8 Ed25519 key: {e}"))
                })?
            }
            PrivateKeyDer::Pkcs1(_) | PrivateKeyDer::Sec1(_) => {
                return Err(rustls::Error::General(
                    "Ed25519 requires PKCS#8 private key".into(),
                ));
            }
            _ => {
                return Err(rustls::Error::General(
                    "unsupported private key format".into(),
                ));
            }
        };
        Ok(Self { key: Arc::new(key) })
    }
}

impl SigningKey for Ed25519SigningKey {
    fn choose_scheme(&self, offered: &[SignatureScheme]) -> Option<Box<dyn Signer>> {
        if offered.contains(&SignatureScheme::ED25519) {
            Some(Box::new(Ed25519Signer {
                key: Arc::clone(&self.key),
            }))
        } else {
            None
        }
    }

    fn algorithm(&self) -> SignatureAlgorithm {
        SignatureAlgorithm::ED25519
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    use p256::elliptic_curve::sec1::ToEncodedPoint;
    use pkcs8::EncodePrivateKey as Pkcs8EncodePrivateKey;
    use rsa::Generate;
    use rsa::pkcs1::{EncodeRsaPrivateKey, EncodeRsaPublicKey};
    use rsa::pkcs8::EncodePrivateKey as RsaEncodePrivateKey;
    use rustls_pki_types::{PrivatePkcs1KeyDer, PrivatePkcs8KeyDer, ServerName};

    const TEST_CA_PEM: &[u8] = b"-----BEGIN CERTIFICATE-----\n\
MIIBjTCCATOgAwIBAgIUMF7CsE9ZbWeWQlXaekMpwMlDrjAwCgYIKoZIzj0EAwIw\n\
FDESMBAGA1UEAwwJU2hvVGVzdENBMB4XDTI2MTIxNzExMTExNFoXDTM2MTIxNDEx\n\
MTExNFowFDESMBAGA1UEAwwJU2hvVGVzdENBMFkwEwYHKoZIzj0CAQYIKoZIzj0D\n\
AQcDQgAEV0onoVwTr1T7wt3qD1v+phBE7KEWVFMs2sQPfBWptKaV1WwaEWWRnJte\n\
sTZHsmL8JMRYKAs+fFpxqSriwUpLEqNjMGEwHQYDVR0OBBYEFHWWOv097MLYNcvs\n\
iu5zfk0aNSnjMB8GA1UdIwQYMBaAFHWWOv097MLYNcvsiu5zfk0aNSnjMA8GA1Ud\n\
EwEB/wQFMAMBAf8wDgYDVR0PAQH/BAQDAgEGMAoGCCqGSM49BAMCA0gAMEUCIGx3\n\
S/W8F/H5T4PR6aJ3jn2qva8dxa1dfs0psQb88JCKAiEAulJEn/z6XAcBpC/yJ47y\n\
XCyH+77dqdO847SwamOOvAE=\n\
-----END CERTIFICATE-----\n";

    const TEST_CERT_PEM: &[u8] = b"-----BEGIN CERTIFICATE-----\n\
MIIBvDCCAWOgAwIBAgIUGRVsNCfoE2+SUUsqPHQrI8+j1kgwCgYIKoZIzj0EAwIw\n\
FDESMBAGA1UEAwwJU2hvVGVzdENBMB4XDTI2MTIxNzExMTExNFoXDTM2MTIxNDEx\n\
MTExNFowFDESMBAGA1UEAwwJbG9jYWxob3N0MFkwEwYHKoZIzj0CAQYIKoZIzj0D\n\
AQcDQgAEiEotJ0DBLuGh8nl8Y+nFfKgLFaRfM1onnL/mTvwGm6B4HKLsAXkqYzus\n\
gkj5KY0+3It2DJpXo55wResIzDlzlKOBkjCBjzAMBgNVHRMBAf8EAjAAMA4GA1Ud\n\
DwEB/wQEAwIHgDATBgNVHSUEDDAKBggrBgEFBQcDATAaBgNVHREEEzARgglsb2Nh\n\
bGhvc3SHBH8AAAEwHQYDVR0OBBYEFEqgLX2pNDCTga1dK0TA8F3uzCpqMB8GA1Ud\n\
IwQYMBaAFHWWOv097MLYNcvsiu5zfk0aNSnjMAoGCCqGSM49BAMCA0cAMEQCID2L\n\
Q1Ur/Kbyh+fsiM4kHvwe+spqSARlclMtItZrO+RFAiBHk0+XaSt/L428OYDPIE4C\n\
qREolDAzWDO3ADk+YNLNaA==\n\
-----END CERTIFICATE-----\n";

    const TEST_KEY_PEM: &[u8] = b"-----BEGIN PRIVATE KEY-----\n\
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgNOIpTCrjAubTZQYT\n\
AENxkNaPhGvbk5dIkZqU5y0IjcGhRANCAASISi0nQMEu4aHyeXxj6cV8qAsVpF8z\n\
Wiecv+ZO/AaboHgcouwBeSpjO6yCSPkpjT7ci3YMmlejnnBF6wjMOXOU\n\
-----END PRIVATE KEY-----\n";

    const TEST_RSA_CA_PEM: &[u8] = b"-----BEGIN CERTIFICATE-----\n\
MIIDHzCCAgegAwIBAgIUC87b3Gad0mlW+O6BZtbe18ye+cswDQYJKoZIhvcNAQEL\n\
BQAwFzEVMBMGA1UEAwwMU2hvUnNhVGVzdENBMB4XDTI2MTIxODE4MDYwNFoXDTM2\n\
MTIxNTE4MDYwNFowFzEVMBMGA1UEAwwMU2hvUnNhVGVzdENBMIIBIjANBgkqhkiG\n\
9w0BAQEFAAOCAQ8AMIIBCgKCAQEAkdCf0WkpI1Uy/aP1apcEpoMUl/5o2bV4a+CZ\n\
hztZbr64yYfCG7iR2Xvxw5RziE1Lpx0pE0niLwopDuoZ2zUrMs0PVubuu9NkommS\n\
hhb+mxyPBg9KKPP6v3LrqzA7f2yIfLdPC9zMFJ9RQDWDw/JlC4N/m7POXPHhytxO\n\
hQeVUe5BOsRI0PZ2wucL1nPLaZcu1mJCz/dcGLuIuPVyzFvy6m7bUcbcI37Z/4Jk\n\
ICHI0T++uyA143uAMnq5V/I9krfBe5U7jIb/NL70Y8XPqxddm+484Oqrla6VlZ4T\n\
HNrRlVhvNxL1Q59blcbJDzxzN2KP8Dj/QxXlZQf+9BKh22mNSwIDAQABo2MwYTAd\n\
BgNVHQ4EFgQURN1HEY1KNBjmYy4yxg31NMNF6WowHwYDVR0jBBgwFoAURN1HEY1K\n\
NBjmYy4yxg31NMNF6WowDwYDVR0TAQH/BAUwAwEB/zAOBgNVHQ8BAf8EBAMCAQYw\n\
DQYJKoZIhvcNAQELBQADggEBAEdY1iBap11o0p5Eh7UfZrtCqeA1BzoGAR9voRU0\n\
Fx2XPnnTEWWb4Bhwhy8h3aKZzMeItWbCb6YUeKKBhJ5JKDnNpMSE375D0gcpvevN\n\
47EiemAbJnDX0KaOKgUDjZnRmVXCdcGSJ/YhVzLHJIH2jxFYxud87b9ZsTHPWx6h\n\
7FKgFoDV5rwbBTKUpeFHnldeC30uGgQ9QJPTdKPKVx/6wUbnlh9sk9hUDeB0Tmm4\n\
uTs5YvVzPYBJbXa2cFngzKa/EJF15aqiF16au9Kh6ICz6z6UZVGHY7BX2fQuoOGx\n\
a5PW2glYfwVw+Ehi/lJZ3/zd7mN5z3Uh4SZAhfxb0OqpjTs=\n\
-----END CERTIFICATE-----\n";

    const TEST_RSA_CERT_PEM: &[u8] = b"-----BEGIN CERTIFICATE-----\n\
MIIDRjCCAi6gAwIBAgIUFSigChebq0ZcPmwNIZnKW1ixuJ4wDQYJKoZIhvcNAQEL\n\
BQAwFzEVMBMGA1UEAwwMU2hvUnNhVGVzdENBMB4XDTI2MTIxODE4MDYwNFoXDTM2\n\
MTIxNTE4MDYwNFowFDESMBAGA1UEAwwJbG9jYWxob3N0MIIBIjANBgkqhkiG9w0B\n\
AQEFAAOCAQ8AMIIBCgKCAQEA3nnZFHbypcrHbJ3WfVt+hJulaFoTm98aaDjXPq7x\n\
NW8LPPe8jNSAiAVKXGJE/oxY+kBVE5KI3OU9zueaDHxDfuWZy14u1lMRPxcifHtt\n\
3L98WFaUkhY9GZUzAzk6VriK7QAbHcFL7FnDhfEV0Cd6jvnlY4CgrI1mZhl2AMHH\n\
bn0dTZEOSPYbgBQ/uNxxlc9zfcImc6AlpN9K1xR31nPsO7B8YyBKGEx9OReXTyOY\n\
4LgCoALBVqA3AUpi4Le5myL+m51b5RpAt+JXtmf/jN/0007ajxokTb4H63Sm/EoO\n\
tgrHplmrjvLKaQgcY4KNdrni/MvmNVcXDqfpeGAOHMel0wIDAQABo4GMMIGJMBQG\n\
A1UdEQQNMAuCCWxvY2FsaG9zdDAMBgNVHRMBAf8EAjAAMA4GA1UdDwEB/wQEAwIH\n\
gDATBgNVHSUEDDAKBggrBgEFBQcDATAdBgNVHQ4EFgQU6hBO2F64zWOWe0FOr1+J\n\
2d1MgqAwHwYDVR0jBBgwFoAURN1HEY1KNBjmYy4yxg31NMNF6WowDQYJKoZIhvcN\n\
AQELBQADggEBAGmqRLZ0lBxOXqwNDcomC935ZAOrtOxSNJ7HERtIrrjkbCE7Wkua\n\
CboRRgI3ohThIjjqJ2EUircJCvxsOGKyT7qjMyqxyth7wC1k3JZ2AYu5o3TVTvNU\n\
ViYqEXSwMk1Vd9XBT6EiIVgi0r7iilzcIKCkPo+zU0jY8iiOVwd772FVKn5rh7QI\n\
0JU9VTOub3WMVNRh97epjs6xGbnQ0r8711kZqIZz3I+WlcYHjAa/bTxbf0NjglN2\n\
GOwMF5fXe4VB7EnOu22Sgne77WY+oC3JwlKL0bhJxh09q7qaou301lOO7hQ7YLFK\n\
uWxMtpTegyyHQdF57wEkLJEgYxbrz5lCEAE=\n\
-----END CERTIFICATE-----\n";

    const TEST_RSA_KEY_PEM: &[u8] = b"-----BEGIN PRIVATE KEY-----\n\
MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQDeedkUdvKlysds\n\
ndZ9W36Em6VoWhOb3xpoONc+rvE1bws897yM1ICIBUpcYkT+jFj6QFUTkojc5T3O\n\
55oMfEN+5ZnLXi7WUxE/FyJ8e23cv3xYVpSSFj0ZlTMDOTpWuIrtABsdwUvsWcOF\n\
8RXQJ3qO+eVjgKCsjWZmGXYAwcdufR1NkQ5I9huAFD+43HGVz3N9wiZzoCWk30rX\n\
FHfWc+w7sHxjIEoYTH05F5dPI5jguAKgAsFWoDcBSmLgt7mbIv6bnVvlGkC34le2\n\
Z/+M3/TTTtqPGiRNvgfrdKb8Sg62CsemWauO8sppCBxjgo12ueL8y+Y1VxcOp+l4\n\
YA4cx6XTAgMBAAECggEAX2kOKfKhOWzvfatrMzOr3J8LnucShcR2hL/rv5wzIeFP\n\
hoQQPq1bufna3CfgwvHZruksE0rCm0lM6pD0xen84E0DWe44U/4n5VC8n3onsYYF\n\
g7UN3mDfLzuHNxix5kMagW2MM4SUVPZiHe04l552tx6Au92MCrRRd/PvYX+5Ua5V\n\
tOwcZGp3DYSRWp3xbwi2rMAZCqVlkoLbHnXKByibMcNnXYrg9GAwBnvrMRyiGD8p\n\
0tlxssFUg1qUhduxqRvI9iH2WSqYHlgW7UpjpzIdNFGPILLJfISiXSW7By2S4m0H\n\
fTmLD+TYNHLmgN78Iq1gm6H4H4XKEQlzuWCziFQhwQKBgQD2zT2auIXFGaH1ZslB\n\
3GQ+0Z1kx/QetTYv+p3kYG+QmrRYi84qdMzr/rsSuZIR4luNiwRivgPesD+mgTeq\n\
9QTizD49ha8xhahX2C8SBJOh870bhjuxHAtbD1kiYaCSB7Ri/YYvd1XBdUticq6S\n\
AKRjdn76JkLKQxMMfMFoo1T4wwKBgQDmxINQJWOug8dkGs/NXPeo2HU4yHyksa7r\n\
YFgc+HrIJIXLMJSlieAKIF3ZxkzELPdj4qGILuO5kc+M/L7IKTXc1eJ+VArYUZy0\n\
WNh2KW1rf5i1xzdv5zoN2QcrFCmM24QLjxzlR+go8nheUAPmwHxR6zv267QCjfC9\n\
18iSs6dNsQKBgQDhIhIrPF3SkXJbUJsQeEH9x+sCzx/Sj01R8RTtCkdbKrSO/WFg\n\
+1EfiiwOhbdIlysa8BBdHqabEj3N3pvwWDhPxy6ToopQ63LIR02Q6xndJ2F/ZTC4\n\
fDOjqlmN8m6uJ1cW4dvxGrPgmOXedWznhKxwityDxjkxFoSe5ILtt+jATwKBgGUp\n\
3M7ztSE6D9zojBRhHwjb63d7HHkuk5oH4FjC7UB0Elsi7ucq7BZEXiAr+Fc/xyv4\n\
nAuRUq91JmGOIyyoND6dXO84dJCkJmhBUpNqUdeAVjfKH5lk6mRLsgLGkfh3+wj+\n\
MhKpVTMuKGpf9XXhCB75Wo5CgeVkyBbRU9JMA5nhAoGAOK7uV7K/OBIp3wRXKG5+\n\
rN8HTHwkkuuG9cHeMerWmUZr3dObttZLsplZsAmhj3Vc8TuMkUmmG8k6UNdKN77D\n\
/e2ktwu95MJY3rA49i7Afy5hCsweWeKqDBdc5CmfFjAeMgOP13AzyshOHikFMyIR\n\
r505x5efhfXsC6a3RlUJdGU=\n\
-----END PRIVATE KEY-----\n";

    fn run_handshake(
        prov: Arc<CryptoProvider>,
        versions: &[&'static rustls::SupportedProtocolVersion],
    ) {
        run_handshake_with_creds(prov, versions, TEST_CA_PEM, TEST_CERT_PEM, TEST_KEY_PEM);
    }

    fn run_handshake_with_creds(
        prov: Arc<CryptoProvider>,
        versions: &[&'static rustls::SupportedProtocolVersion],
        ca_pem: &[u8],
        cert_pem: &[u8],
        key_pem: &[u8],
    ) {
        let mut ca_cur = std::io::Cursor::new(ca_pem);
        let mut roots = rustls::RootCertStore::empty();
        for cert in rustls_pemfile::certs(&mut ca_cur) {
            roots.add(cert.unwrap()).unwrap();
        }
        let mut cert_cur = std::io::Cursor::new(cert_pem);
        let certs: Vec<_> = rustls_pemfile::certs(&mut cert_cur)
            .collect::<Result<_, _>>()
            .unwrap();
        let mut key_cur = std::io::Cursor::new(key_pem);
        let key = rustls_pemfile::private_key(&mut key_cur).unwrap().unwrap();

        let server_cfg = Arc::new(
            rustls::ServerConfig::builder_with_provider(Arc::clone(&prov))
                .with_protocol_versions(versions)
                .unwrap()
                .with_no_client_auth()
                .with_single_cert(certs, key)
                .unwrap(),
        );
        let client_cfg = Arc::new(
            rustls::ClientConfig::builder_with_provider(prov)
                .with_protocol_versions(versions)
                .unwrap()
                .with_root_certificates(roots)
                .with_no_client_auth(),
        );

        let mut server = rustls::ServerConnection::new(server_cfg).unwrap();
        let mut client =
            rustls::ClientConnection::new(client_cfg, ServerName::try_from("localhost").unwrap())
                .unwrap();

        let mut buf = Vec::new();
        for _ in 0..16 {
            buf.clear();
            while client.wants_write() {
                client.write_tls(&mut buf).unwrap();
            }
            if !buf.is_empty() {
                let mut cur = std::io::Cursor::new(&buf);
                server.read_tls(&mut cur).unwrap();
                server.process_new_packets().unwrap();
            }
            buf.clear();
            while server.wants_write() {
                server.write_tls(&mut buf).unwrap();
            }
            if !buf.is_empty() {
                let mut cur = std::io::Cursor::new(&buf);
                client.read_tls(&mut cur).unwrap();
                client.process_new_packets().unwrap();
            }
            if !client.is_handshaking() && !server.is_handshaking() {
                break;
            }
        }
        assert!(!client.is_handshaking());
        assert!(!server.is_handshaking());

        client.writer().write_all(b"ping-over-tls").unwrap();
        buf.clear();
        client.write_tls(&mut buf).unwrap();
        server.read_tls(&mut std::io::Cursor::new(&buf)).unwrap();
        server.process_new_packets().unwrap();
        let mut got = [0u8; 13];
        server.reader().read_exact(&mut got).unwrap();
        assert_eq!(&got, b"ping-over-tls");
    }

    #[test]
    fn tls13_and_tls12_handshakes_all_suites_and_kx() {
        for &suite in &[
            TLS13_AES_128_GCM_SHA256,
            TLS13_AES_256_GCM_SHA384,
            TLS13_CHACHA20_POLY1305_SHA256,
        ] {
            for &kx in ALL_KX_GROUPS {
                let mut p = provider();
                p.cipher_suites = vec![suite];
                p.kx_groups = vec![kx];
                run_handshake(Arc::new(p), &[&rustls::version::TLS13]);
            }
        }
        for &suite in &[
            TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256,
            TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384,
            TLS_ECDHE_ECDSA_WITH_CHACHA20_POLY1305_SHA256,
        ] {
            for &kx in ALL_KX_GROUPS {
                let mut p = provider();
                p.cipher_suites = vec![suite];
                p.kx_groups = vec![kx];
                run_handshake(Arc::new(p), &[&rustls::version::TLS12]);
            }
        }
        for &suite in &[
            TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,
            TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384,
            TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305_SHA256,
        ] {
            let mut p = provider();
            p.cipher_suites = vec![suite];
            run_handshake_with_creds(
                Arc::new(p),
                &[&rustls::version::TLS12],
                TEST_RSA_CA_PEM,
                TEST_RSA_CERT_PEM,
                TEST_RSA_KEY_PEM,
            );
        }
        // Invalid private key DER preserves per-algorithm parse diagnostics.
        let err = load_any_private_key(&PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(vec![
            0x30, 0x00,
        ])))
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("rsa:") && msg.contains("p256:"), "got: {msg}");
    }

    #[test]
    fn rsa_p256_p384_ed25519_sign_and_verify_roundtrip() {
        let msg = b"shojs pure-rust tls provider test message";

        // RSA: PKCS#8 + PKCS#1 decode, all 6 schemes (PSS + PKCS1v15).
        let rsa_priv = rsa::PrivateKey::generate();
        let rsa_pub_der = rsa_priv.to_public_key().to_pkcs1_der().unwrap();
        let pkcs8_der = rsa_priv.to_pkcs8_der().unwrap();
        let pkcs1_der = rsa_priv.to_pkcs1_der().unwrap();

        let k_pkcs8 = load_any_private_key(&PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(
            pkcs8_der.as_bytes().to_vec(),
        )))
        .unwrap();
        let k_pkcs1 = load_any_private_key(&PrivateKeyDer::Pkcs1(PrivatePkcs1KeyDer::from(
            pkcs1_der.as_bytes().to_vec(),
        )))
        .unwrap();

        let rsa_pairs: &[(SignatureScheme, &dyn SignatureVerificationAlgorithm)] = &[
            (SignatureScheme::RSA_PSS_SHA512, RSA_PSS_SHA512),
            (SignatureScheme::RSA_PSS_SHA384, RSA_PSS_SHA384),
            (SignatureScheme::RSA_PSS_SHA256, RSA_PSS_SHA256),
            (SignatureScheme::RSA_PKCS1_SHA512, RSA_PKCS1_SHA512),
            (SignatureScheme::RSA_PKCS1_SHA384, RSA_PKCS1_SHA384),
            (SignatureScheme::RSA_PKCS1_SHA256, RSA_PKCS1_SHA256),
        ];
        for &(scheme, verifier) in rsa_pairs {
            for key in [&k_pkcs8, &k_pkcs1] {
                let signer = key.choose_scheme(&[scheme]).expect("RSA scheme supported");
                let sig = signer.sign(msg).unwrap();
                verifier
                    .verify_signature(rsa_pub_der.as_bytes(), msg, &sig)
                    .expect("RSA signature should verify");
                assert!(
                    verifier
                        .verify_signature(rsa_pub_der.as_bytes(), b"tampered", &sig)
                        .is_err()
                );
            }
        }

        // ECDSA P-256 (PKCS#8 + SEC1).
        let p256_sk = p256::ecdsa::SigningKey::random(&mut OsRng);
        let p256_vk = p256_sk.verifying_key().to_encoded_point(false);
        let p256_p8 = p256_sk.to_pkcs8_der().unwrap();
        let p256_sec1 = p256::SecretKey::from(&p256_sk).to_sec1_der().unwrap();
        for der in [
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(p256_p8.as_bytes().to_vec())),
            PrivateKeyDer::Sec1(rustls_pki_types::PrivateSec1KeyDer::from(
                p256_sec1.to_vec(),
            )),
        ] {
            let k = load_any_private_key(&der).unwrap();
            let sig = k
                .choose_scheme(&[SignatureScheme::ECDSA_NISTP256_SHA256])
                .unwrap()
                .sign(msg)
                .unwrap();
            ECDSA_P256_SHA256
                .verify_signature(p256_vk.as_bytes(), msg, &sig)
                .unwrap();
        }

        // ECDSA P-384 (PKCS#8 + SEC1).
        let p384_sk = p384::ecdsa::SigningKey::random(&mut OsRng);
        let p384_vk = p384_sk.verifying_key().to_encoded_point(false);
        let p384_p8 = p384_sk.to_pkcs8_der().unwrap();
        let p384_sec1 = p384::SecretKey::from(&p384_sk).to_sec1_der().unwrap();
        for der in [
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(p384_p8.as_bytes().to_vec())),
            PrivateKeyDer::Sec1(rustls_pki_types::PrivateSec1KeyDer::from(
                p384_sec1.to_vec(),
            )),
        ] {
            let k = load_any_private_key(&der).unwrap();
            let sig = k
                .choose_scheme(&[SignatureScheme::ECDSA_NISTP384_SHA384])
                .unwrap()
                .sign(msg)
                .unwrap();
            ECDSA_P384_SHA384
                .verify_signature(p384_vk.as_bytes(), msg, &sig)
                .unwrap();
        }

        // Ed25519 (PKCS#8).
        let ed_sk = ed25519_dalek::SigningKey::generate(&mut OsRng);
        let ed_vk = ed_sk.verifying_key();
        let ed_p8 = ed_sk.to_pkcs8_der().unwrap();
        let k = load_any_private_key(&PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(
            ed_p8.as_bytes().to_vec(),
        )))
        .unwrap();
        let sig = k
            .choose_scheme(&[SignatureScheme::ED25519])
            .unwrap()
            .sign(msg)
            .unwrap();
        ED25519
            .verify_signature(ed_vk.as_bytes(), msg, &sig)
            .unwrap();
    }

    #[test]
    fn reject_short_records_and_low_order_x25519() {
        // Low-order all-zero X25519 peer public key must fail cleanly.
        let kx = X25519.start().unwrap();
        assert!(kx.complete(&[0u8; 32]).is_err());

        // Compressed SEC1 ECDHE key shares (0x02/0x03) must be rejected per RFC 8446 §4.2.8.2.
        let p256_sk = p256::ecdh::EphemeralSecret::random(&mut OsRng);
        let p256_compressed = p256::PublicKey::from(&p256_sk).to_encoded_point(true);
        assert_eq!(p256_compressed.as_bytes().len(), 33);
        assert!(
            SecP256R1
                .start()
                .unwrap()
                .complete(p256_compressed.as_bytes())
                .is_err()
        );

        let p384_sk = p384::ecdh::EphemeralSecret::random(&mut OsRng);
        let p384_compressed = p384::PublicKey::from(&p384_sk).to_encoded_point(true);
        assert_eq!(p384_compressed.as_bytes().len(), 49);
        assert!(
            SecP384R1
                .start()
                .unwrap()
                .complete(p384_compressed.as_bytes())
                .is_err()
        );

        // 1024-bit RSA keys must be rejected by the WebPKI >= 2048-bit floor.
        struct TestOsRng;
        impl rsa::rand_core::TryRng for TestOsRng {
            type Error = core::convert::Infallible;
            fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
                Ok(OsRng.next_u32())
            }
            fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
                Ok(OsRng.next_u64())
            }
            fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
                OsRng.fill_bytes(dst);
                Ok(())
            }
        }
        impl rsa::rand_core::TryCryptoRng for TestOsRng {}
        let weak_rsa =
            rsa::PrivateKey::new(&mut TestOsRng, 1024).expect("1024-bit RSA test keygen");
        let weak_pub_der = weak_rsa.to_public_key().to_pkcs1_der().unwrap();
        let weak_sig = weak_rsa
            .pkcs1v15_sign::<rsa::sha2::Sha256>(b"weak-key-msg")
            .unwrap();
        assert!(
            RSA_PKCS1_SHA256
                .verify_signature(weak_pub_der.as_bytes(), b"weak-key-msg", &weak_sig)
                .is_err()
        );

        // Short TLS 1.2 ChaCha20 record (< 16-byte tag) must return DecryptError, never panic.
        let mut dec = Tls12ChaCha20Poly1305.decrypter(AeadKey::from([0u8; 32]), &[0u8; 12]);
        let mut short = [1u8; 4];
        let msg = InboundOpaqueMessage::new(
            ContentType::ApplicationData,
            ProtocolVersion::TLSv1_2,
            &mut short,
        );
        assert!(dec.decrypt(msg, 0).is_err());

        // extract_keys returns the exact matching ConnectionTrafficSecrets variant.
        assert!(matches!(
            Tls13Aead::<aes_gcm::Aes128Gcm>(PhantomData)
                .extract_keys(AeadKey::from([0u8; 32]), Iv::new([0u8; 12]))
                .unwrap(),
            ConnectionTrafficSecrets::Aes128Gcm { .. }
        ));
        assert!(matches!(
            Tls13Aead::<aes_gcm::Aes256Gcm>(PhantomData)
                .extract_keys(AeadKey::from([0u8; 32]), Iv::new([0u8; 12]))
                .unwrap(),
            ConnectionTrafficSecrets::Aes256Gcm { .. }
        ));
        assert!(matches!(
            Tls12Gcm::<aes_gcm::Aes256Gcm>(PhantomData)
                .extract_keys(AeadKey::from([0u8; 32]), &[0u8; 4], &[0u8; 8])
                .unwrap(),
            ConnectionTrafficSecrets::Aes256Gcm { .. }
        ));
        assert!(
            Tls12Gcm::<aes_gcm::Aes128Gcm>(PhantomData)
                .extract_keys(AeadKey::from([0u8; 32]), &[0u8; 3], &[0u8; 8])
                .is_err()
        );
    }
}
