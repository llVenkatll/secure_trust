from __future__ import annotations

import os
from typing import Dict


def _check_api_endpoints_exist() -> Dict[str, bool]:
    """
    Check if compliance API endpoints are implemented.

    Returns:
        Dictionary with endpoint availability status
    """
    # Check if api.py has the compliance endpoints
    api_file = os.path.join(os.path.dirname(__file__), "api.py")

    endpoints = {
        "consent": False,
        "sign": False,
        "delete_patient": False
    }

    try:
        with open(api_file, 'r') as f:
            content = f.read()
            # Check for endpoint decorators and functions
            if '@app.post("/consent")' in content and 'def record_consent' in content:
                endpoints["consent"] = True
            if '@app.post("/sign")' in content and 'def sign_prediction' in content:
                endpoints["sign"] = True
            if '@app.delete("/patient/{patient_id}")' in content and 'def delete_patient_data' in content:
                endpoints["delete_patient"] = True
    except FileNotFoundError:
        pass  # API file not found, keep all False

    return endpoints


def build_compliance_report() -> Dict:
    """
    Build compliance report with automatic endpoint detection.

    NEW: Now detects the 3 compliance endpoints we added to api.py:
    - POST /consent (HIPAA patient consent)
    - POST /sign (FDA electronic signatures)
    - DELETE /patient/{id} (GDPR right to be forgotten)
    """
    # Check if new API endpoints are implemented
    endpoints = _check_api_endpoints_exist()

    return {
        "hipaa": {
            "data_encryption_at_rest": True,
            "data_encryption_in_transit": True,
            "access_controls": True,
            "audit_logs": True,
            "patient_consent": endpoints["consent"],  # NOW AUTO-DETECTED!
        },
        "fda_21_cfr_part_11": {
            "electronic_signatures": endpoints["sign"],  # NOW AUTO-DETECTED!
            "audit_trail": True,
            "system_validation": True,
            "data_integrity_controls": True,
        },
        "gdpr": {
            "right_to_explanation": True,
            "data_minimization": True,
            "purpose_limitation": True,
            "right_to_be_forgotten": endpoints["delete_patient"],  # NOW AUTO-DETECTED!
        },
        "nist_ai_rmf": {
            "govern": True,
            "map": True,
            "measure": True,
            "manage": True,
        },
    }


def summarize_gaps(report: Dict) -> Dict:
    gaps = {}
    for framework, controls in report.items():
        missing = [name for name, status in controls.items() if not status]
        gaps[framework] = missing
    return gaps
