#!/usr/bin/env bash
# One-time Google Cloud setup for the Cloud Run deploy (D3). Safe to re-run: every
# step checks whether its resource exists first, and IAM bindings are idempotent.
# Run it yourself, once billing is active:  bash scripts/gcp-setup.sh
# It creates resources but never stores secret values, and it does not touch GitHub.
set -euo pipefail

PROJECT_ID="rag-demo-518606"
REGION="us-east1"
# Images live on GitHub's container registry (public, free), not Artifact Registry,
# whose 0.5 GB free storage a ~1 GB image would exceed.
RUNTIME_SA_NAME="rag-api-runtime"
DEPLOYER_SA_NAME="rag-api-deployer"
POOL="github"
PROVIDER="github-oidc"
GITHUB_REPO="imakshug/rag-system"
GITHUB_REF="refs/heads/main"
SECRETS=(OPENROUTER_API_KEY DATABASE_URL)
BILLING_ACCOUNT="01C2C2-E02003-B7161F"
BUDGET_NAME="rag-demo-budget"
BUDGET_AMOUNT="100INR"                      # currency must match the billing account
CREATE_BUDGET="${CREATE_BUDGET:-true}"      # CREATE_BUDGET=false skips it

RUNTIME_SA="${RUNTIME_SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
DEPLOYER_SA="${DEPLOYER_SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

step() { echo; echo "==> $*"; }
quiet() { "$@" >/dev/null 2>&1; }

gcloud config set project "$PROJECT_ID" >/dev/null

step "Checking that billing is enabled"
if [[ "$(gcloud billing projects describe "$PROJECT_ID" --format='value(billingEnabled)')" != "True" ]]; then
  echo "Billing is not enabled on $PROJECT_ID. Link a billing account first, then re-run."
  exit 1
fi
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"

step "Enabling APIs (no-op for ones already on)"
# iam: service accounts and the identity pool. cloudresourcemanager: project IAM
# bindings. billingbudgets: the budget below.
gcloud services enable \
  run.googleapis.com \
  secretmanager.googleapis.com \
  iam.googleapis.com \
  iamcredentials.googleapis.com \
  sts.googleapis.com \
  cloudresourcemanager.googleapis.com \
  billingbudgets.googleapis.com

ensure_sa() {  # name, display name
  if quiet gcloud iam service-accounts describe "$1@${PROJECT_ID}.iam.gserviceaccount.com"; then
    echo "Service account $1 exists."
  else
    gcloud iam service-accounts create "$1" --display-name="$2"
    sleep 10  # a new service account takes a few seconds before IAM bindings accept it
  fi
}

step "Service accounts"
ensure_sa "$RUNTIME_SA_NAME" "rag-system Cloud Run runtime"
ensure_sa "$DEPLOYER_SA_NAME" "rag-system GitHub Actions deployer"

step "Secrets (created empty; values are added by you below)"
for name in "${SECRETS[@]}"; do
  if quiet gcloud secrets describe "$name"; then
    echo "Secret $name exists."
  else
    gcloud secrets create "$name" --replication-policy=automatic
  fi
  # The runtime account reads only these secrets, nothing else in the project.
  gcloud secrets add-iam-policy-binding "$name" \
    --member="serviceAccount:$RUNTIME_SA" --role=roles/secretmanager.secretAccessor >/dev/null
done

step "Deployer permissions"
# run.admin, not run.developer: --allow-unauthenticated sets the service's IAM policy
# (run.services.setIamPolicy), which run.developer lacks.
gcloud projects add-iam-policy-binding "$PROJECT_ID" --condition=None \
  --member="serviceAccount:$DEPLOYER_SA" --role=roles/run.admin >/dev/null
# Deploy revisions that run as the runtime account, and as no other account.
gcloud iam service-accounts add-iam-policy-binding "$RUNTIME_SA" \
  --member="serviceAccount:$DEPLOYER_SA" --role=roles/iam.serviceAccountUser >/dev/null

step "Workload Identity Federation (GitHub OIDC, no JSON keys)"
# Note: a deleted pool or provider keeps its name reserved for 30 days.
if quiet gcloud iam workload-identity-pools describe "$POOL" --location=global; then
  echo "Pool $POOL exists."
else
  gcloud iam workload-identity-pools create "$POOL" --location=global --display-name="GitHub Actions"
fi
condition="assertion.repository=='${GITHUB_REPO}' && assertion.ref=='${GITHUB_REF}'"
if quiet gcloud iam workload-identity-pools providers describe "$PROVIDER" \
  --location=global --workload-identity-pool="$POOL"; then
  echo "Provider $PROVIDER exists; re-applying its condition."
  gcloud iam workload-identity-pools providers update-oidc "$PROVIDER" \
    --location=global --workload-identity-pool="$POOL" --attribute-condition="$condition" >/dev/null
else
  gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" \
    --location=global --workload-identity-pool="$POOL" --display-name="GitHub OIDC" \
    --issuer-uri="https://token.actions.githubusercontent.com" \
    --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
    --attribute-condition="$condition"
fi
POOL_ID="projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}"
WIF_PROVIDER="${POOL_ID}/providers/${PROVIDER}"
# Only tokens from this repo (and, via the provider condition, from main) may act as the deployer.
gcloud iam service-accounts add-iam-policy-binding "$DEPLOYER_SA" \
  --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/${POOL_ID}/attribute.repository/${GITHUB_REPO}" >/dev/null

if [[ "$CREATE_BUDGET" == "true" ]]; then
  step "Budget alert $BUDGET_NAME ($BUDGET_AMOUNT, 50/90/100%)"
  if [[ -n "$(gcloud billing budgets list --billing-account="$BILLING_ACCOUNT" \
    --filter="displayName=$BUDGET_NAME" --format='value(name)')" ]]; then
    echo "Exists."
  else
    # Alerts only: a budget never caps spending. Creating a budget needs the
    # Billing Account Administrator or Costs Manager role on the billing account.
    gcloud billing budgets create --billing-account="$BILLING_ACCOUNT" \
      --display-name="$BUDGET_NAME" --budget-amount="$BUDGET_AMOUNT" \
      --filter-projects="projects/$PROJECT_ID" \
      --threshold-rule=percent=0.5 --threshold-rule=percent=0.9 --threshold-rule=percent=1.0
  fi
fi

cat <<EOF

==> Done. Next steps (run them yourself)

1. Add each secret value from stdin, so it never lands in shell history or arguments.
   Run one line, paste the value (nothing is shown), press Enter. printf adds no
   trailing newline, which would otherwise become part of the value:

     read -rs v && printf %s "\$v" | gcloud secrets versions add OPENROUTER_API_KEY --data-file=- ; unset v
     read -rs v && printf %s "\$v" | gcloud secrets versions add DATABASE_URL --data-file=- ; unset v
   (DATABASE_URL: the Neon production branch string, from "neon cs production".)

2. Set the GitHub repo variables the deploy workflow reads (none of these are secret):

     gh variable set GCP_PROJECT_ID --body "$PROJECT_ID"
     gh variable set GCP_REGION --body "$REGION"
     gh variable set GCP_WIF_PROVIDER --body "$WIF_PROVIDER"
     gh variable set GCP_DEPLOYER_SA --body "$DEPLOYER_SA"
     gh variable set GCP_RUNTIME_SA --body "$RUNTIME_SA"
     gh variable set CLOUD_RUN_SERVICE --body "rag-api"
     gh variable set OPENROUTER_MODEL --body "openai/gpt-6-luna"
     gh variable set ALLOWED_ORIGINS --body ""            # the Pages URL, once it exists
     gh variable set USE_DATABASE_URL --body "false"      # "true" after DATABASE_URL has a version

Values:
  WIF provider:  $WIF_PROVIDER
  Deployer SA:   $DEPLOYER_SA
  Runtime SA:    $RUNTIME_SA

3. The first deploy run pushes the image, then fails at the deploy step: new GitHub
   packages start private and Cloud Run pulls without credentials. Make it public
   once (GitHub > your profile > Packages > rag-system-api > Package settings >
   Change visibility > Public), then re-run the workflow.
EOF
