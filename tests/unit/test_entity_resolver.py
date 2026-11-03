"""Unit tests for EntityResolver multi-tier normalization and deduplication."""

from medtext2kg.resolution.entity_resolver import EntityResolver, normalize_text


def test_normalize_text():
    assert normalize_text("  Đau đầu!!  ") == "đau đầu"
    assert normalize_text("Type-2   Diabetes...") == "type 2 diabetes"
    assert normalize_text("Shortness of breath") == "shortness of breath"


def test_resolver_exact_match():
    resolver = EntityResolver()
    res = resolver.resolve("Asthma")
    assert res.is_resolved
    assert res.canonical_id == "SNOMED:195967001"
    assert res.preferred_label == "Asthma"
    assert res.matched_via == "exact"
    assert res.resolution_confidence == 1.0
    assert res.specialty == "Respiratory"
    assert res.category == "Disease"


def test_resolver_alias_match_vietnamese():
    resolver = EntityResolver()
    # Both 'nhức đầu' and 'đau đầu' resolve to the exact same canonical ID
    res1 = resolver.resolve("nhức đầu")
    res2 = resolver.resolve("đau đầu")
    res3 = resolver.resolve("cephalalgia")

    assert res1.is_resolved
    assert res2.is_resolved
    assert res3.is_resolved

    assert res1.canonical_id == "SNOMED:25064002"
    assert res2.canonical_id == "SNOMED:25064002"
    assert res3.canonical_id == "SNOMED:25064002"

    assert res1.preferred_label == "Headache"
    assert res2.preferred_label == "Headache"
    assert res3.preferred_label == "Headache"
    assert res1.matched_via == "alias"


def test_resolver_fuzzy_matching_typo_tolerance():
    resolver = EntityResolver(fuzzy_threshold=0.8)
    # Slight typo in 'amlodipine' -> 'amlodipin' or 'hypertension' -> 'hypertention'
    res = resolver.resolve("hypertention")
    assert res.is_resolved
    assert res.canonical_id == "SNOMED:59621000"
    assert res.preferred_label == "Essential Hypertension"
    assert res.matched_via in ("fuzzy", "alias")
    assert res.resolution_confidence >= 0.8


def test_resolver_unresolved_fallback():
    resolver = EntityResolver()
    res = resolver.resolve("unrelated_fictional_syndrome_xyz_99")
    assert not res.is_resolved
    assert res.canonical_id == "UNRESOLVED"
    assert res.preferred_label == "unrelated_fictional_syndrome_xyz_99"
    assert res.matched_via == "unresolved"
    assert res.resolution_confidence == 0.0


def test_resolver_multi_specialty_coverage():
    resolver = EntityResolver()

    # Respiratory
    resp = resolver.resolve("khó thở")
    assert resp.is_resolved
    assert resp.canonical_id == "SNOMED:267036007"
    assert resp.specialty == "Respiratory"

    # Gastrointestinal
    gi = resolver.resolve("trào ngược dạ dày")
    assert gi.is_resolved
    assert gi.canonical_id == "SNOMED:235595009"
    assert gi.specialty == "Gastrointestinal"

    # Cardiology
    cardio = resolver.resolve("suy tim")
    assert cardio.is_resolved
    assert cardio.canonical_id == "SNOMED:42343007"
    assert cardio.specialty == "Cardiology"

    # Infectious
    inf = resolver.resolve("sốt xuất huyết")
    assert inf.is_resolved
    assert inf.canonical_id == "SNOMED:38362002"
    assert inf.specialty == "Infectious"
