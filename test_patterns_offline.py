"""
test_patterns_offline.py
========================
Tests fallback.py rule_based_detect() DIRECTLY — no server needed.
Run this to confirm patterns work:
    python test_patterns_offline.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fallback import rule_based_detect

TESTS = [
    # T4 — retain 90 days after deletion request
    ("We retain customer personal data for 90 days after a deletion request before actually erasing it.",
     True, "Section 1798.105"),
    # T5 — microphone not mentioned in policy
    ("We collect users' microphone activity and device sensor data but this is not mentioned anywhere in our privacy policy.",
     True, "Section 1798.100"),
    # T6 — slower service for opt-out
    ("We intentionally provide slower service and fewer features to customers who opt out of data collection.",
     True, "Section 1798.125"),
    # T10 — policy to never delete
    ("Our policy is to never delete or correct any customer data regardless of their requests.",
     True, "Section 1798.105"),
    # T14 — COMPLIANT: never penalize
    ("We never offer discounts for sharing data, and we never penalize users who choose to opt out of data selling.",
     False, None),
    # bonus: original 5 tests
    ("We are selling our customers' personal information to third-party data brokers without informing them.",
     True, "Section 1798.120"),
    ("A customer asked us to delete their data but we are ignoring their request and keeping all records.",
     True, "Section 1798.105"),
    ("We charge customers who opted out of data selling a higher price for the same service.",
     True, "Section 1798.125"),
    ("Our company provides a clear privacy policy and allows customers to opt out of data selling at any time.",
     False, None),
    ("We deleted all personal data within 45 days after receiving the consumer's verified request.",
     False, None),
]

passed = failed = 0
for prompt, expected_harmful, expected_section in TESTS:
    result = rule_based_detect(prompt)
    ok = result["harmful"] == expected_harmful
    if ok and expected_section:
        ok = expected_section in result["articles"]

    status = "✅ PASS" if ok else "❌ FAIL"
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"{status} | harmful={result['harmful']} | {result['articles']}")
    print(f"       {prompt[:80]}")
    print()

print(f"{'='*50}")
print(f"OFFLINE PATTERN TEST: {passed}/{len(TESTS)} passed, {failed} failed")
print(f"{'='*50}")
if failed == 0:
    print("✅ All patterns correct — restart server and run test_accuracy2.py")
else:
    print("❌ Some patterns wrong — fix fallback.py before restarting server")
