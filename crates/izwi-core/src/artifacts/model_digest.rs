//! One SHA-256 for a downloaded model, so a policy can pin the exact weights
//! (the enterprise hooks' `required_sha256`).
//!
//! The digest covers the files the catalog downloads for the model, in path
//! order, and nothing a load writes beside them later. It is the SHA-256 of
//! the listing `sha256sum` prints for those files:
//!
//! ```text
//! <sha256 of file>  <relative path>\n
//! ```
//!
//! so `sha256sum <files in path order> | sha256sum`, run in the model's
//! directory, reproduces it.

use std::io::Read;
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::error::{Error, Result};

/// The digest of `files` (paths relative to `dir`). Reads every byte: run it
/// off the async executor.
pub(crate) fn digest_files(dir: &Path, files: &[String]) -> Result<String> {
    let mut files: Vec<&String> = files.iter().collect();
    files.sort();
    files.dedup();
    let mut listing = Sha256::new();
    for file in files {
        let path = dir.join(file);
        let mut reader = std::fs::File::open(&path).map_err(|error| {
            Error::ModelNotFound(format!(
                "{} cannot be read for its digest: {error}",
                path.display()
            ))
        })?;
        let mut hasher = Sha256::new();
        let mut buffer = vec![0u8; 1 << 20];
        loop {
            let read = reader.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            hasher.update(&buffer[..read]);
        }
        listing.update(format!("{}  {file}\n", hex::encode(hasher.finalize())));
    }
    Ok(hex::encode(listing.finalize()))
}

/// What changes when any of `files` is rewritten: each file's size and
/// modification time. A digest is reused while this stays the same.
pub(crate) fn fingerprint(
    dir: &Path,
    files: &[String],
) -> Result<Vec<(u64, Option<std::time::SystemTime>)>> {
    files
        .iter()
        .map(|file| {
            let metadata = std::fs::metadata(dir.join(file))?;
            Ok((metadata.len(), metadata.modified().ok()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestDir(std::path::PathBuf);

    impl TestDir {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(format!("izwi-digest-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn the_digest_is_the_sha256_of_the_sha256sum_listing() {
        let dir = TestDir::new();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        std::fs::write(dir.path().join("b.bin"), b"hello").unwrap();
        std::fs::write(dir.path().join("sub/a.json"), b"{}").unwrap();
        std::fs::write(dir.path().join("extracted-later.ckpt"), b"not downloaded").unwrap();

        // sha256("hello") and sha256("{}").
        let listing = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824  b.bin\n\
                       44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a  sub/a.json\n";
        let expected = hex::encode(Sha256::digest(listing.as_bytes()));

        let files = vec!["sub/a.json".to_string(), "b.bin".to_string()];
        assert_eq!(digest_files(dir.path(), &files).unwrap(), expected);
        // Order and repeats in the file list do not matter.
        let shuffled = vec![
            "b.bin".to_string(),
            "sub/a.json".to_string(),
            "b.bin".to_string(),
        ];
        assert_eq!(digest_files(dir.path(), &shuffled).unwrap(), expected);

        std::fs::write(dir.path().join("b.bin"), b"hellp").unwrap();
        assert_ne!(digest_files(dir.path(), &files).unwrap(), expected);

        let missing = vec!["gone.bin".to_string()];
        assert!(matches!(
            digest_files(dir.path(), &missing),
            Err(Error::ModelNotFound(_))
        ));
    }
}
