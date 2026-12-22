use std::sync::Arc;

// oracle: mutant Load the platform roots again for every connection.
#[test]
fn connections_share_the_platform_roots() {
    let first = ironrdp_tls::platform_root_certificates().unwrap();
    let second = ironrdp_tls::platform_root_certificates().unwrap();

    assert!(!first.is_empty());
    assert!(Arc::ptr_eq(&first, &second));
}
