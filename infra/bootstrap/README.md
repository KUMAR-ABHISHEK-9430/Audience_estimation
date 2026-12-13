# Bootstrap: permissions for the developer's IAM user

Terraform runs as your own IAM user. `PowerUserAccess` covers S3, Glue, Athena and the rest, but
deliberately excludes IAM. The pipeline needs a few IAM roles (Glue job role, GitHub Actions role,
later ECS and Step Functions roles), so the user also needs `developer-iam-policy.json`:

- create, change and delete **only roles named `audience-estimation-*`**,
- pass those roles **only to** Glue, ECS tasks, Step Functions and EventBridge Scheduler,
- manage the GitHub Actions OIDC provider.

It cannot touch users, groups, other roles or its own permissions, so it cannot escalate itself.
This policy is created once by hand (as root or an admin), because Terraform cannot grant its own
caller permissions: that is the chicken-and-egg step every Terraform project has.
