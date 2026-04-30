#!/bin/bash
################################################################################
# TrustMed Improvements - Simple Sequential Runner
#
# This script runs all tests sequentially (no tmux required).
# You can also copy individual commands to run in your own tmux setup.
#
# Usage:
#   ./run_all.sh                    # Run everything
#   ./run_all.sh verify             # Just verification tests
#   ./run_all.sh pipeline           # Just full pipeline
#   ./run_all.sh api                # Just API server
#
################################################################################

set -e  # Exit on error

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# Setup environment
export TRUSTMED_CONFIG_PATH="$PROJECT_DIR/configs/default_config.json"
export TRUSTMED_API_TOKEN="${TRUSTMED_API_TOKEN:-dev-test-token-$(date +%s)}"
export TRUSTMED_AUDIT_DIR="${TRUSTMED_AUDIT_DIR:-/tmp/trustmed_audit}"

mkdir -p "$TRUSTMED_AUDIT_DIR"

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}TrustMed Improvements Test Suite${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""
echo -e "Config: $TRUSTMED_CONFIG_PATH"
echo -e "Token:  $TRUSTMED_API_TOKEN"
echo -e "Audit:  $TRUSTMED_AUDIT_DIR"
echo ""

# Activate virtual environment if it exists
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
    echo -e "${GREEN}✓ Virtual environment activated${NC}"
elif [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
    echo -e "${GREEN}✓ Virtual environment activated${NC}"
else
    echo -e "${YELLOW}⚠ No virtual environment found (looking for .venv or venv)${NC}"
    echo -e "Consider creating one: python3 -m venv .venv"
fi

################################################################################
# Functions for each task
################################################################################

verify() {
    echo ""
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}1. Quick Verification Tests${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo ""

    if [ ! -f "test_improvements.py" ]; then
        echo -e "${RED}Error: test_improvements.py not found${NC}"
        exit 1
    fi

    python test_improvements.py

    echo ""
    echo -e "${GREEN}✓ Verification tests completed${NC}"
}

pipeline() {
    echo ""
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}2. Full Pipeline Execution${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo ""
    echo "This will run the complete TrustMed pipeline with:"
    echo "  ✓ Advanced features (25 total)"
    echo "  ✓ XGBoost classifier"
    echo "  ✓ Improved DP-SGD privacy"
    echo "  ✓ Cost-sensitive fairness"
    echo "  ✓ Adversarial training"
    echo "  ✓ Robustness tests"
    echo ""
    echo "Expected runtime: 5-10 minutes"
    echo ""

    if [ ! -f "scripts/run_pipeline.py" ]; then
        echo -e "${RED}Error: scripts/run_pipeline.py not found${NC}"
        exit 1
    fi

    python scripts/run_pipeline.py --config configs/default_config.json

    echo ""
    echo -e "${GREEN}✓ Pipeline completed${NC}"
    echo ""
    echo "Results saved to:"
    echo "  - outputs/summary.json"
    echo "  - outputs/summary.md"
    echo ""
    echo "View results:"
    echo "  cat outputs/summary.json | jq"
}

api() {
    echo ""
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}3. API Server${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo ""
    echo "Starting API server with compliance endpoints..."
    echo ""
    echo "Endpoints:"
    echo "  GET  /health                - Health check"
    echo "  POST /predict               - Risk prediction"
    echo "  POST /consent               - Patient consent (HIPAA)"
    echo "  POST /sign                  - Electronic signature (FDA)"
    echo "  DELETE /patient/{id}        - Right to be forgotten (GDPR)"
    echo ""
    echo "Server: http://localhost:8000"
    echo "API Docs: http://localhost:8000/docs"
    echo ""
    echo -e "${YELLOW}Press Ctrl+C to stop the server${NC}"
    echo ""

    if [ ! -f "scripts/run_api.py" ]; then
        echo -e "${RED}Error: scripts/run_api.py not found${NC}"
        exit 1
    fi

    python scripts/run_api.py --config configs/default_config.json
}

api_tests() {
    echo ""
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}4. API Endpoint Tests${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo ""
    echo "Testing all compliance endpoints..."
    echo ""

    BASE_URL="http://localhost:8000"

    # Check if server is running
    if ! curl -s "$BASE_URL/health" > /dev/null 2>&1; then
        echo -e "${RED}Error: API server not running at $BASE_URL${NC}"
        echo "Start the server first: ./run_all.sh api"
        exit 1
    fi

    echo -e "${GREEN}✓ Server is running${NC}"
    echo ""

    # 1. Health check
    echo "1. Testing health endpoint..."
    curl -s "$BASE_URL/health" | jq
    echo ""

    # 2. Consent
    echo "2. Testing consent endpoint (HIPAA)..."
    curl -s -X POST "$BASE_URL/consent" \
        -H "Authorization: Bearer $TRUSTMED_API_TOKEN" \
        -H "Content-Type: application/json" \
        -d '{
            "patient_id": "PAT001",
            "consent_granted": true,
            "consent_version": "v1.0"
        }' | jq
    echo ""

    # 3. Signature
    echo "3. Testing signature endpoint (FDA)..."
    curl -s -X POST "$BASE_URL/sign" \
        -H "Authorization: Bearer $TRUSTMED_API_TOKEN" \
        -H "Content-Type: application/json" \
        -d '{
            "prediction_id": "PRED001",
            "clinician_id": "DR001",
            "clinician_name": "Dr. Jane Smith"
        }' | jq
    echo ""

    # 4. Deletion
    echo "4. Testing deletion endpoint (GDPR)..."
    curl -s -X DELETE "$BASE_URL/patient/PAT001" \
        -H "Authorization: Bearer $TRUSTMED_API_TOKEN" \
        -H "Content-Type: application/json" \
        -d '{
            "patient_id": "PAT001",
            "deletion_reason": "patient_request",
            "confirm": true
        }' | jq
    echo ""

    echo -e "${GREEN}✓ All API tests completed${NC}"
    echo ""
    echo "Check audit logs:"
    echo "  cat $TRUSTMED_AUDIT_DIR/consent_log.jsonl | jq"
    echo "  cat $TRUSTMED_AUDIT_DIR/signature_log.jsonl | jq"
    echo "  cat $TRUSTMED_AUDIT_DIR/deletion_log.jsonl | jq"
}

show_help() {
    echo "Usage: ./run_all.sh [command]"
    echo ""
    echo "Commands:"
    echo "  (no args)    Run verification tests and full pipeline"
    echo "  verify       Run quick verification tests only"
    echo "  pipeline     Run full pipeline only"
    echo "  api          Start API server (Ctrl+C to stop)"
    echo "  api-test     Test API endpoints (requires server running)"
    echo "  all          Run everything sequentially"
    echo "  help         Show this help"
    echo ""
    echo "Examples:"
    echo "  ./run_all.sh              # Quick tests + pipeline"
    echo "  ./run_all.sh verify       # Just verification"
    echo "  ./run_all.sh api          # Start server"
    echo ""
    echo "Manual tmux setup:"
    echo "  # Window 1: Verification"
    echo "  ./run_all.sh verify"
    echo ""
    echo "  # Window 2: Pipeline"
    echo "  ./run_all.sh pipeline"
    echo ""
    echo "  # Window 3: API Server"
    echo "  ./run_all.sh api"
    echo ""
    echo "  # Window 4: API Tests"
    echo "  ./run_all.sh api-test"
}

################################################################################
# Main
################################################################################

case "${1:-default}" in
    verify)
        verify
        ;;
    pipeline)
        pipeline
        ;;
    api)
        api
        ;;
    api-test)
        api_tests
        ;;
    all)
        verify
        pipeline
        echo ""
        echo -e "${BLUE}========================================${NC}"
        echo -e "${BLUE}Summary${NC}"
        echo -e "${BLUE}========================================${NC}"
        echo ""
        echo "✓ Verification tests completed"
        echo "✓ Full pipeline completed"
        echo ""
        echo "To start API server: ./run_all.sh api"
        echo "To test API: ./run_all.sh api-test"
        ;;
    help|-h|--help)
        show_help
        ;;
    default)
        # Default: run verification and pipeline
        verify
        pipeline
        ;;
    *)
        echo -e "${RED}Unknown command: $1${NC}"
        echo ""
        show_help
        exit 1
        ;;
esac

echo ""
echo -e "${GREEN}Done!${NC}"
