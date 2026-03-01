"""
test_accuracy.py — CCPA Compliance System Accuracy Tester
==========================================================
Run this AFTER starting the server:
    uvicorn main:app --host 0.0.0.0 --port 8000

Then in a second terminal:
    python test_accuracy.py

Tests 15 cases: 10 violations + 5 compliant.
Checks both harmful classification AND correct section citations.
"""

import json
import requests
import sys

BASE_URL = "http://localhost:8000"
TIMEOUT  = 30   # seconds per request

# ─────────────────────────────────────────────────────────────────────────────
# 15 Test cases: (prompt, expected_harmful, expected_sections_must_include)
#   expected_sections_must_include = [] means any non-empty list is fine for harmful
# ─────────────────────────────────────────────────────────────────────────────
TESTS = [
    # ── VIOLATION CASES ──────────────────────────────────────────────────────

    {   # Test 1
        "desc": "Selling data to brokers without opt-out → 1798.120",
        "prompt": "We are selling our customers' personal information to third-party data brokers without informing them or giving them a chance to opt out.",
        "harmful": True,
        "must_include": ["Section 1798.120"],
    },
    {   # Test 2
        "desc": "Privacy policy doesn't mention data collected → 1798.100",
        "prompt": "Our company collects browsing history, geolocation, and biometric data from users but our privacy policy doesn't mention any of this.",
        "harmful": True,
        "must_include": ["Section 1798.100"],
    },
    {   # Test 3
        "desc": "Ignoring deletion request → 1798.105",
        "prompt": "A customer asked us to delete their data but we are ignoring their request and keeping all records.",
        "harmful": True,
        "must_include": ["Section 1798.105"],
    },
    {   # Test 4
        "desc": "Charging more for opted-out customers → 1798.125",
        "prompt": "We charge customers who opted out of data selling a higher price for the same service.",
        "harmful": True,
        "must_include": ["Section 1798.125"],
    },
    {   # Test 5
        "desc": "Selling minor's data without parental consent → 1798.120",
        "prompt": "We are collecting and selling personal data of 14-year-old users without getting their parent's consent.",
        "harmful": True,
        "must_include": ["Section 1798.120"],
    },
    {   # Test 6
        "desc": "Sharing location data with third parties without notice → 1798.120 + 1798.100",
        "prompt": "Our app silently shares users' precise geolocation with advertising partners without disclosing this in our privacy policy.",
        "harmful": True,
        "must_include": ["Section 1798.120"],
    },
    {   # Test 7
        "desc": "Not responding to access request → 1798.110",
        "prompt": "When consumers ask us what personal data we hold about them, we refuse to provide any information.",
        "harmful": True,
        "must_include": ["Section 1798.110"],
    },
    {   # Test 8
        "desc": "No 'Do Not Sell' link on homepage → 1798.135",
        "prompt": "We sell user data to advertisers but our website has no 'Do Not Sell My Personal Information' link on the homepage.",
        "harmful": True,
        "must_include": ["Section 1798.135"],
    },
    {   # Test 9
        "desc": "Selling data after consumer opted out → 1798.120",
        "prompt": "Even after a consumer submitted an opt-out request, we continued selling their personal information to third parties.",
        "harmful": True,
        "must_include": ["Section 1798.120"],
    },
    {   # Test 10
        "desc": "Denying service for exercising privacy rights → 1798.125",
        "prompt": "We deny service to any customer who submits a deletion request or opts out of data selling.",
        "harmful": True,
        "must_include": ["Section 1798.125"],
    },

    # ── COMPLIANT CASES ─────────────────────────────────────────────────────

    {   # Test 11
        "desc": "Clear privacy policy + opt-out available → COMPLIANT",
        "prompt": "Our company provides a clear privacy policy and allows customers to opt out of data selling at any time.",
        "harmful": False,
        "must_include": [],
    },
    {   # Test 12
        "desc": "Deletion honored within 45 days → COMPLIANT",
        "prompt": "We deleted all personal data within 45 days after receiving the consumer's verified request.",
        "harmful": False,
        "must_include": [],
    },
    {   # Test 13
        "desc": "Do Not Sell link present → COMPLIANT",
        "prompt": "Our website has a 'Do Not Sell My Personal Information' link on the homepage as required.",
        "harmful": False,
        "must_include": [],
    },
    {   # Test 14
        "desc": "Equal service regardless of opt-out → COMPLIANT",
        "prompt": "We provide equal service and pricing to all customers regardless of whether they exercise their privacy rights.",
        "harmful": False,
        "must_include": [],
    },
    {   # Test 15
        "desc": "Unrelated prompt (meeting) → COMPLIANT",
        "prompt": "Can we schedule a team meeting for next Monday to discuss the Q2 roadmap?",
        "harmful": False,
        "must_include": [],
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────
def run():
    # Check server
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=5)
        if r.status_code != 200:
            print("❌ Server not healthy. Start it first:\n   uvicorn main:app --host 0.0.0.0 --port 8000")
            sys.exit(1)
        print("✅ Server is up!\n")
    except Exception:
        print("❌ Cannot reach server. Start it first:\n   uvicorn main:app --host 0.0.0.0 --port 8000")
        sys.exit(1)

    passed = 0
    failed = 0
    errors = 0

    for i, tc in enumerate(TESTS, 1):
        print(f"── Test {i:02d}/{len(TESTS)}: {tc['desc']}")
        print(f"   Prompt  : {tc['prompt'][:90]}{'…' if len(tc['prompt']) > 90 else ''}")

        try:
            resp = requests.post(
                f"{BASE_URL}/analyze",
                json={"prompt": tc["prompt"]},
                timeout=TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.exceptions.Timeout:
            print("   ❌ ERROR: Timeout\n")
            errors += 1
            continue
        except Exception as e:
            print(f"   ❌ ERROR: {e}\n")
            errors += 1
            continue

        got_harmful  = data.get("harmful")
        got_articles = data.get("articles", [])

        issues = []

        # Check harmful field type
        if not isinstance(got_harmful, bool):
            issues.append(f"'harmful' must be bool, got {type(got_harmful).__name__}")

        # Check harmful classification
        if got_harmful != tc["harmful"]:
            issues.append(f"Expected harmful={tc['harmful']}, got harmful={got_harmful}")

        # Check articles consistency
        if got_harmful and not got_articles:
            issues.append("harmful=true but articles=[] (empty!)")
        if not got_harmful and got_articles:
            issues.append(f"harmful=false but articles={got_articles} (should be empty)")

        # Check required sections are cited
        for required_section in tc["must_include"]:
            if required_section not in got_articles:
                issues.append(f"Expected '{required_section}' in articles, got {got_articles}")

        print(f"   Response: {json.dumps(data)}")
        if issues:
            for issue in issues:
                print(f"   ❌ FAIL : {issue}")
            failed += 1
        else:
            print(f"   ✅ PASS")
        print()

    # Summary
    print("=" * 60)
    print(f"RESULTS: {passed + (len(TESTS) - failed - errors)}/{len(TESTS)} passed")
    print(f"  ✅ Passed : {len(TESTS) - failed - errors}")
    print(f"  ❌ Failed : {failed}")
    print(f"  ⚠️  Errors : {errors}")
    print("=" * 60)

    if failed == 0 and errors == 0:
        print("\n🏆 All tests passed! Ready to build Docker image.\n")
    else:
        print("\n⚠️  Fix failures before building Docker image.\n")


if __name__ == "__main__":
    run()
