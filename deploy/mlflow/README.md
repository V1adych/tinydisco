# TinyDisco MLflow on Ubuntu 24.04

Use a VM with a stable public IPv4 address. Allow inbound TCP 80 for Let's Encrypt validation and 443 for the dashboard and API. Keep SSH available. MLflow's port 5000 stays inside Docker.

From the repository root, replace the example address with the VM's address.

```bash
ip=203.0.113.10
ssh "root@$ip" 'mkdir -p /opt/mlflow'
scp deploy/mlflow/{compose.yaml,nginx.conf,start.sh} "root@$ip:/opt/mlflow/"
ssh -t "root@$ip" "cd /opt/mlflow && bash start.sh $ip"
```

The script installs Docker Compose if needed, enables Docker at boot and prompts for a new password for **tinydisco**. It saves the IP in `/opt/mlflow/.env` and the bcrypt hash in `.htpasswd`. Certbot accepts the Let's Encrypt terms and registers without email. No domain is needed.

Open `https://<IP>/` and sign in. For TinyDisco, set these variables in the **local repository's** untracked `.env` and reload the shell environment.

```dotenv
MLFLOW_TRACKING_URI=https://203.0.113.10
MLFLOW_TRACKING_USERNAME=tinydisco
MLFLOW_TRACKING_PASSWORD=replace-with-the-password-you-entered
```

Verify from the training machine. The first request should return 401 and the second should prompt for the password and return OK.

```bash
curl -sS -o /dev/null -w '%{http_code}\n' "$MLFLOW_TRACKING_URI/health"
curl -fsS -u tinydisco "$MLFLOW_TRACKING_URI/health"
```

## Operations

Run these commands as root in `/opt/mlflow`.

- **Restart or update** with `bash start.sh`. It reuses the saved IP and password. After editing the mounted Nginx config, run `docker compose exec nginx nginx -t && docker compose exec nginx nginx -s reload`.
- **Check startup** with `docker compose ps` and `docker compose logs --tail=60`. If issuance fails, check the IP and inbound port 80, then run `docker compose restart certbot` and `bash start.sh`.
- **Rotate the password** with `htpasswd -B .htpasswd tinydisco`, then `bash start.sh && docker compose up -d --force-recreate --no-deps nginx`. Update the training credentials too.
- **Back up** by stopping the stack with `docker compose stop`, copying `data/`, `.env` and `.htpasswd` to protected storage off the VM, then running `bash start.sh`. The SQLite database and checkpoint files live together under `data/`. Restore these files before starting a replacement VM.

Certbot checks for renewal every 12 hours and retries failures hourly. Nginx reloads every 6 hours. Keep port 80 reachable for future challenges. The named `certificates` volume holds the certificate and ACME account keys. Avoid `docker compose down -v` on the VM.
