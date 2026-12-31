//! Pure-Rust cryptography handlers for the Node host service broker.

use aes::cipher::{BlockDecryptMut, BlockEncryptMut, KeyIvInit, StreamCipher};
use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes128Gcm, Aes256Gcm};
use cbc::{Decryptor as CbcDecryptor, Encryptor as CbcEncryptor};
use chacha20poly1305::ChaCha20Poly1305;
use ctr::Ctr128BE;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use hkdf::Hkdf;
use hmac::{Hmac, Mac};
use md5::Md5;
use p256::ecdsa::signature::Verifier;
use p256::ecdsa::{Signature as EcSignature, SigningKey as EcKey, VerifyingKey as EcPublic};
use p256::pkcs8::{DecodePrivateKey, DecodePublicKey, EncodePrivateKey, EncodePublicKey};
use rand_core::OsRng;
use sha1::Sha1;
use sha2::{Digest, Sha256, Sha384, Sha512};
use x25519_dalek::{PublicKey as X25519Public, StaticSecret as X25519Secret};

use super::{ServiceError, SliceReader};

/// Maximum PBKDF2 iteration count permitted per host service call.
const MAX_PBKDF2_ITERATIONS: u32 = 1_000_000;
/// Maximum derived key length for PBKDF2/scrypt KDF operations.
const MAX_KDF_KEYLEN: usize = 1024;
/// Maximum HKDF output length per RFC 5869 (`255 * HashLen` for SHA-512 = 16,320 bytes).
const MAX_HKDF_KEYLEN: usize = 255 * 64;
/// Maximum scrypt work memory (`128 * N * r * p <= 64 MiB`).
const MAX_SCRYPT_MEMORY_BYTES: u64 = 64 * 1024 * 1024;

struct CipherParams<'a> {
    encrypt: bool,
    alg: &'static str,
    key_len: usize,
    key: &'a [u8],
    iv: &'a [u8],
    aad: &'a [u8],
    tag: &'a [u8],
    data: &'a [u8],
}

fn normalize_hash_alg(alg: &str) -> String {
    alg.to_ascii_lowercase().replace('-', "")
}

pub(super) fn handle_crypto_hash(body: &[u8], out: &mut Vec<u8>) -> Result<(), ServiceError> {
    let mut r = SliceReader::new(body);
    let alg = normalize_hash_alg(r.read_len8_str()?);
    if matches!(alg.as_str(), "shake128" | "shake256") {
        use shake::{ExtendableOutput, Shake128, Shake256, Update};
        let len = r.read_u32()? as usize;
        if len > super::MAX_SVC_REPLY_BYTES.saturating_sub(out.len()) {
            return Err(ServiceError::new("digest exceeds service reply limit"));
        }
        let start = out.len();
        out.resize(start + len, 0);
        let data = r.read_rest();
        if alg == "shake128" {
            Shake128::default()
                .chain(data)
                .finalize_xof_into(&mut out[start..]);
        } else {
            Shake256::default()
                .chain(data)
                .finalize_xof_into(&mut out[start..]);
        }
        return Ok(());
    }
    let data = r.read_rest();
    match alg.as_str() {
        "md5" => out.extend_from_slice(&Md5::digest(data)),
        "sha1" => out.extend_from_slice(&Sha1::digest(data)),
        "sha256" => out.extend_from_slice(&Sha256::digest(data)),
        "sha384" => out.extend_from_slice(&Sha384::digest(data)),
        "sha512" => out.extend_from_slice(&Sha512::digest(data)),
        other => {
            return Err(ServiceError::new(format!(
                "Digest method not supported: {other}"
            )));
        }
    }
    Ok(())
}

fn run_hmac<M: Mac + KeyInit>(
    key: &[u8],
    data: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), ServiceError> {
    let mut mac =
        <M as Mac>::new_from_slice(key).map_err(|_| ServiceError::new("invalid hmac key"))?;
    mac.update(data);
    out.extend_from_slice(&mac.finalize().into_bytes());
    Ok(())
}

pub(super) fn handle_crypto_hmac(body: &[u8], out: &mut Vec<u8>) -> Result<(), ServiceError> {
    let mut r = SliceReader::new(body);
    let alg = normalize_hash_alg(r.read_len8_str()?);
    let key = r.read_len32_bytes()?;
    let data = r.read_rest();
    match alg.as_str() {
        "md5" => run_hmac::<Hmac<Md5>>(key, data, out),
        "sha1" => run_hmac::<Hmac<Sha1>>(key, data, out),
        "sha256" => run_hmac::<Hmac<Sha256>>(key, data, out),
        "sha384" => run_hmac::<Hmac<Sha384>>(key, data, out),
        "sha512" => run_hmac::<Hmac<Sha512>>(key, data, out),
        other => Err(ServiceError::new(format!(
            "HMAC digest not supported: {other}"
        ))),
    }
}

pub(super) fn handle_crypto_pbkdf2(body: &[u8], out: &mut Vec<u8>) -> Result<(), ServiceError> {
    let mut r = SliceReader::new(body);
    let alg = normalize_hash_alg(r.read_len8_str()?);
    let iterations = r.read_u32()?;
    let keylen = r.read_u32()? as usize;
    if iterations == 0 || iterations > MAX_PBKDF2_ITERATIONS || keylen > MAX_KDF_KEYLEN {
        return Err(ServiceError::new("invalid pbkdf2 parameters"));
    }
    let password = r.read_len32_bytes()?;
    let salt = r.read_rest();
    let base = out.len();
    out.resize(base + keylen, 0);
    let dst = &mut out[base..];
    match alg.as_str() {
        "sha1" => pbkdf2::pbkdf2_hmac::<Sha1>(password, salt, iterations, dst),
        "sha256" => pbkdf2::pbkdf2_hmac::<Sha256>(password, salt, iterations, dst),
        "sha384" => pbkdf2::pbkdf2_hmac::<Sha384>(password, salt, iterations, dst),
        "sha512" => pbkdf2::pbkdf2_hmac::<Sha512>(password, salt, iterations, dst),
        other => {
            out.truncate(base);
            return Err(ServiceError::new(format!(
                "PBKDF2 digest not supported: {other}"
            )));
        }
    }
    Ok(())
}

pub(super) fn handle_crypto_hkdf(body: &[u8], out: &mut Vec<u8>) -> Result<(), ServiceError> {
    let mut r = SliceReader::new(body);
    let alg = normalize_hash_alg(r.read_len8_str()?);
    let keylen = r.read_u32()? as usize;
    if keylen > MAX_HKDF_KEYLEN {
        return Err(ServiceError::new("invalid hkdf keylen"));
    }
    let ikm = r.read_len32_bytes()?;
    let salt = r.read_len32_bytes()?;
    let info = r.read_rest();
    let salt_opt = if salt.is_empty() { None } else { Some(salt) };
    let base = out.len();
    out.resize(base + keylen, 0);
    let dst = &mut out[base..];
    let res = match alg.as_str() {
        "sha256" => Hkdf::<Sha256>::new(salt_opt, ikm).expand(info, dst),
        "sha384" => Hkdf::<Sha384>::new(salt_opt, ikm).expand(info, dst),
        "sha512" => Hkdf::<Sha512>::new(salt_opt, ikm).expand(info, dst),
        "sha1" => Hkdf::<Sha1>::new(salt_opt, ikm).expand(info, dst),
        other => {
            out.truncate(base);
            return Err(ServiceError::new(format!(
                "HKDF digest not supported: {other}"
            )));
        }
    };
    if res.is_err() {
        out.truncate(base);
        return Err(ServiceError::new("hkdf keylen too large"));
    }
    Ok(())
}

pub(super) fn handle_crypto_scrypt(body: &[u8], out: &mut Vec<u8>) -> Result<(), ServiceError> {
    let mut r = SliceReader::new(body);
    let keylen = r.read_u32()? as usize;
    let n = r.read_u32()?;
    let block_size = r.read_u32()?;
    let parallel = r.read_u32()?;
    if keylen > MAX_KDF_KEYLEN || !n.is_power_of_two() || n < 2 || block_size == 0 || parallel == 0
    {
        return Err(ServiceError::new("invalid scrypt parameters"));
    }
    let work_mem = 128u64
        .saturating_mul(u64::from(n))
        .saturating_mul(u64::from(block_size))
        .saturating_mul(u64::from(parallel));
    if work_mem > MAX_SCRYPT_MEMORY_BYTES {
        return Err(ServiceError::new(
            "scrypt memory limit exceeded (max 64 MiB)",
        ));
    }
    let log_n = n.trailing_zeros() as u8;
    let password = r.read_len32_bytes()?;
    let salt = r.read_rest();
    let params = scrypt::Params::new(log_n, block_size, parallel, keylen)
        .map_err(|e| ServiceError::new(format!("invalid scrypt params: {e}")))?;
    let base = out.len();
    out.resize(base + keylen, 0);
    if let Err(e) = scrypt::scrypt(password, salt, &params, &mut out[base..]) {
        out.truncate(base);
        return Err(ServiceError::new(format!("scrypt failed: {e}")));
    }
    Ok(())
}

fn run_aead<C>(p: CipherParams<'_>, out: &mut Vec<u8>) -> Result<(), ServiceError>
where
    C: AeadInPlace + KeyInit,
    aead::Nonce<C>: From<[u8; 12]>,
    aead::Tag<C>: From<[u8; 16]>,
{
    if p.key.len() != p.key_len || p.iv.len() != 12 {
        return Err(ServiceError::new(format!(
            "{} requires {}-byte key and 12-byte iv",
            p.alg, p.key_len
        )));
    }
    let cipher = C::new_from_slice(p.key).map_err(|_| ServiceError::new("invalid key"))?;
    let iv_arr: [u8; 12] =
        p.iv.try_into()
            .map_err(|_| ServiceError::new("invalid 12-byte iv"))?;
    let nonce: aead::Nonce<C> = iv_arr.into();
    let base = out.len();
    if p.encrypt {
        // Wire format: [16-byte auth tag][ciphertext] written in place.
        out.reserve(16 + p.data.len());
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(p.data);
        let tag = cipher
            .encrypt_in_place_detached(&nonce, p.aad, &mut out[base + 16..])
            .map_err(|_| {
                out.truncate(base);
                ServiceError::new(format!("{} encrypt failed", p.alg))
            })?;
        out[base..base + 16].copy_from_slice(tag.as_ref());
        Ok(())
    } else {
        let tag_arr: [u8; 16] = p.tag.try_into().map_err(|_| {
            ServiceError::new(format!("{} decrypt requires 16-byte auth tag", p.alg))
        })?;
        let tag: aead::Tag<C> = tag_arr.into();
        out.extend_from_slice(p.data);
        cipher
            .decrypt_in_place_detached(&nonce, p.aad, &mut out[base..], &tag)
            .map_err(|_| {
                out.truncate(base);
                ServiceError::new("Unsupported state or unable to authenticate data")
            })
    }
}

pub(super) fn handle_crypto_cipher(body: &[u8], out: &mut Vec<u8>) -> Result<(), ServiceError> {
    let mut r = SliceReader::new(body);
    let encrypt = r.read_u8()? != 0;
    let alg = r.read_len8_str()?.to_ascii_lowercase();
    let key = r.read_len32_bytes()?;
    let iv = r.read_len32_bytes()?;
    let aad = r.read_len32_bytes()?;
    let tag = r.read_len32_bytes()?;
    let data = r.read_rest();

    let params = |name: &'static str, key_len: usize| CipherParams {
        encrypt,
        alg: name,
        key_len,
        key,
        iv,
        aad,
        tag,
        data,
    };

    match alg.as_str() {
        "aes-128-gcm" => run_aead::<Aes128Gcm>(params("aes-128-gcm", 16), out),
        "aes-256-gcm" => run_aead::<Aes256Gcm>(params("aes-256-gcm", 32), out),
        "chacha20-poly1305" => run_aead::<ChaCha20Poly1305>(params("chacha20-poly1305", 32), out),
        "aes-128-cbc" => run_aes_cbc::<aes::Aes128>(encrypt, key, iv, data, 16, out),
        "aes-192-cbc" => run_aes_cbc::<aes::Aes192>(encrypt, key, iv, data, 24, out),
        "aes-256-cbc" => run_aes_cbc::<aes::Aes256>(encrypt, key, iv, data, 32, out),
        "aes-128-ctr" => run_stream_cipher::<Ctr128BE<aes::Aes128>>(key, iv, data, 16, out),
        "aes-192-ctr" => run_stream_cipher::<Ctr128BE<aes::Aes192>>(key, iv, data, 24, out),
        "aes-256-ctr" => run_stream_cipher::<Ctr128BE<aes::Aes256>>(key, iv, data, 32, out),
        other => Err(ServiceError::new(format!("Unknown cipher: {other}"))),
    }
}

fn run_aes_cbc<C>(
    encrypt: bool,
    key: &[u8],
    iv: &[u8],
    data: &[u8],
    key_len: usize,
    out: &mut Vec<u8>,
) -> Result<(), ServiceError>
where
    C: aes::cipher::BlockCipher + aes::cipher::BlockEncrypt + aes::cipher::BlockDecrypt + KeyInit,
    CbcEncryptor<C>: KeyIvInit,
    CbcDecryptor<C>: KeyIvInit,
{
    if key.len() != key_len || iv.len() != 16 {
        return Err(ServiceError::new("invalid AES-CBC key or iv length"));
    }
    let base = out.len();
    if encrypt {
        let enc = CbcEncryptor::<C>::new_from_slices(key, iv)
            .map_err(|_| ServiceError::new("invalid AES-CBC key/iv"))?;
        out.reserve(data.len() + 16);
        out.extend_from_slice(data);
        out.resize(base + data.len() + 16, 0);
        let res = enc
            .encrypt_padded_mut::<aes::cipher::block_padding::Pkcs7>(&mut out[base..], data.len())
            .map(|s| s.len());
        let Ok(out_len) = res else {
            out.truncate(base);
            return Err(ServiceError::new("AES-CBC pad error"));
        };
        out.truncate(base + out_len);
        Ok(())
    } else {
        let dec = CbcDecryptor::<C>::new_from_slices(key, iv)
            .map_err(|_| ServiceError::new("invalid AES-CBC key/iv"))?;
        out.extend_from_slice(data);
        let res = dec
            .decrypt_padded_mut::<aes::cipher::block_padding::Pkcs7>(&mut out[base..])
            .map(|s| s.len());
        let Ok(out_len) = res else {
            out.truncate(base);
            return Err(ServiceError::new("bad decrypt (invalid PKCS#7 padding)"));
        };
        out.truncate(base + out_len);
        Ok(())
    }
}

fn run_stream_cipher<S: KeyIvInit + StreamCipher>(
    key: &[u8],
    iv: &[u8],
    data: &[u8],
    key_len: usize,
    out: &mut Vec<u8>,
) -> Result<(), ServiceError> {
    if key.len() != key_len || iv.len() != 16 {
        return Err(ServiceError::new("invalid AES-CTR key or iv length"));
    }
    let mut cipher =
        S::new_from_slices(key, iv).map_err(|_| ServiceError::new("invalid AES-CTR key/iv"))?;
    let base = out.len();
    out.extend_from_slice(data);
    cipher.apply_keystream(&mut out[base..]);
    Ok(())
}

fn ec_public_key(bytes: &[u8]) -> Result<EcPublic, ServiceError> {
    // Registry PEM can contain a single unwrapped base64 line.
    let spki;
    let der = if bytes.starts_with(b"-----BEGIN PUBLIC KEY-----") {
        let mut input = bytes;
        spki = rustls_pemfile::public_keys(&mut input)
            .next()
            .and_then(Result::ok)
            .ok_or_else(|| ServiceError::new("invalid public key PEM"))?;
        spki.as_ref()
    } else {
        bytes
    };
    EcPublic::from_public_key_der(der).map_err(|_| ServiceError::new("invalid P-256 public key"))
}

pub(super) fn handle_crypto_keygen(body: &[u8], out: &mut Vec<u8>) -> Result<(), ServiceError> {
    let mut r = SliceReader::new(body);
    let kind = r.read_u8()?;
    match kind {
        0 => {
            let sk = SigningKey::generate(&mut OsRng);
            let vk = sk.verifying_key();
            out.reserve(72);
            out.extend_from_slice(&32u32.to_le_bytes());
            out.extend_from_slice(&sk.to_bytes());
            out.extend_from_slice(&32u32.to_le_bytes());
            out.extend_from_slice(&vk.to_bytes());
            Ok(())
        }
        1 => {
            let sk = X25519Secret::random_from_rng(OsRng);
            let pk = X25519Public::from(&sk);
            out.reserve(72);
            out.extend_from_slice(&32u32.to_le_bytes());
            out.extend_from_slice(&sk.to_bytes());
            out.extend_from_slice(&32u32.to_le_bytes());
            out.extend_from_slice(pk.as_bytes());
            Ok(())
        }
        2 => {
            let key = EcKey::random(&mut OsRng);
            let private = key
                .to_pkcs8_der()
                .map_err(|_| ServiceError::new("invalid P-256 private key"))?;
            let public = key
                .verifying_key()
                .to_public_key_der()
                .map_err(|_| ServiceError::new("invalid P-256 public key"))?;
            for bytes in [private.as_bytes(), public.as_bytes()] {
                out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(bytes);
            }
            Ok(())
        }
        // Public-key import returns the same record with no private key.
        3 => {
            let public = ec_public_key(r.read_rest())?
                .to_public_key_der()
                .map_err(|_| ServiceError::new("invalid P-256 public key"))?;
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(public.as_bytes().len() as u32).to_le_bytes());
            out.extend_from_slice(public.as_bytes());
            Ok(())
        }
        _ => Err(ServiceError::new(format!("unsupported keygen kind {kind}"))),
    }
}

pub(super) fn handle_crypto_sign(body: &[u8], out: &mut Vec<u8>) -> Result<(), ServiceError> {
    let mut r = SliceReader::new(body);
    let kind = r.read_u8()?;
    if kind == 2 {
        let key = EcKey::from_pkcs8_der(r.read_len32_bytes()?)
            .map_err(|_| ServiceError::new("invalid P-256 private key"))?;
        let signature: EcSignature = key.sign(r.read_rest());
        out.extend_from_slice(signature.to_der().as_bytes());
        return Ok(());
    }
    if kind != 0 {
        return Err(ServiceError::new("unsupported signing key type"));
    }
    let priv_bytes = r.read_len32_bytes()?;
    let data = r.read_rest();
    let arr: [u8; 32] = priv_bytes
        .try_into()
        .map_err(|_| ServiceError::new("Ed25519 private key must be 32 bytes"))?;
    let sk = SigningKey::from_bytes(&arr);
    out.extend_from_slice(&sk.sign(data).to_bytes());
    Ok(())
}

pub(super) fn handle_crypto_verify(body: &[u8], out: &mut Vec<u8>) -> Result<(), ServiceError> {
    let mut r = SliceReader::new(body);
    let kind = r.read_u8()?;
    if kind == 2 {
        let bytes = r.read_len32_bytes()?;
        let key = ec_public_key(bytes)?;
        let signature = EcSignature::from_der(r.read_len32_bytes()?);
        let valid = signature.is_ok_and(|sig| key.verify(r.read_rest(), &sig).is_ok());
        out.push(u8::from(valid));
        return Ok(());
    }
    if kind != 0 {
        return Err(ServiceError::new("unsupported verification key type"));
    }
    let pub_bytes = r.read_len32_bytes()?;
    let sig_bytes = r.read_len32_bytes()?;
    let data = r.read_rest();
    let pk_arr: [u8; 32] = pub_bytes
        .try_into()
        .map_err(|_| ServiceError::new("Ed25519 public key must be 32 bytes"))?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| ServiceError::new("Ed25519 signature must be 64 bytes"))?;
    let vk = VerifyingKey::from_bytes(&pk_arr)
        .map_err(|_| ServiceError::new("invalid Ed25519 public key"))?;
    let sig = Signature::from_bytes(&sig_arr);
    out.push(u8::from(vk.verify_strict(data, &sig).is_ok()));
    Ok(())
}

pub(super) fn handle_crypto_dh(body: &[u8], out: &mut Vec<u8>) -> Result<(), ServiceError> {
    let mut r = SliceReader::new(body);
    let kind = r.read_u8()?;
    if kind != 1 {
        return Err(ServiceError::new("only X25519 key agreement is supported"));
    }
    let priv_bytes = r.read_len32_bytes()?;
    let pub_bytes = r.read_rest();
    let sk_arr: [u8; 32] = priv_bytes
        .try_into()
        .map_err(|_| ServiceError::new("X25519 private key must be 32 bytes"))?;
    let pk_arr: [u8; 32] = pub_bytes
        .try_into()
        .map_err(|_| ServiceError::new("X25519 public key must be 32 bytes"))?;
    let sk = X25519Secret::from(sk_arr);
    let pk = X25519Public::from(pk_arr);
    out.extend_from_slice(sk.diffie_hellman(&pk).as_bytes());
    Ok(())
}
