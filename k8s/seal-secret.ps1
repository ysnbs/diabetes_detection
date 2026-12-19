# Encrypt the GitHub token into a SealedSecret. The plain secret never touches disk or git.
# Requires: kubectl, kubeseal, and the sealed-secrets controller in the cluster:
#   kubectl apply -f https://github.com/bitnami-labs/sealed-secrets/releases/latest/download/controller.yaml
param(
    [Parameter(Mandatory = $true)][string]$Repo,          # e.g. your-user/diabetes-detection
    [Parameter(Mandatory = $true)][SecureString]$Token,
    [Parameter(Mandatory = $true)][string]$Bucket,        # S3 bucket for the labeled production data
    [Parameter(Mandatory = $true)][string]$AwsKeyId,      # IAM user allowed only s3:PutObject on feedback/*
    [Parameter(Mandatory = $true)][SecureString]$AwsSecret,
    [string]$Region = "eu-west-3"
)
$plain = [System.Net.NetworkCredential]::new("", $Token).Password
$awsPlain = [System.Net.NetworkCredential]::new("", $AwsSecret).Password
$webhook = [Convert]::ToBase64String((1..32 | ForEach-Object { Get-Random -Maximum 256 }) -as [byte[]])
kubectl create secret generic drift-service-secrets -n diabetes-mlops `
    --from-literal=GITHUB_TOKEN=$plain --from-literal=GITHUB_REPO=$Repo `
    --from-literal=ALERT_WEBHOOK_TOKEN=$webhook `
    --from-literal=FEEDBACK_URI="s3://$Bucket/feedback/labeled.csv" `
    --from-literal=AWS_ACCESS_KEY_ID=$AwsKeyId --from-literal=AWS_SECRET_ACCESS_KEY=$awsPlain `
    --from-literal=AWS_DEFAULT_REGION=$Region `
    --dry-run=client -o yaml |
    kubeseal --format yaml > k8s/02-sealed-secret.yaml
Write-Host "Wrote k8s/02-sealed-secret.yaml (safe to commit)"
