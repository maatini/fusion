# Fusion — Production Deployment Guide

> Slice 15: Production Readiness. Docker, Kubernetes, Monitoring, Alerting, Runbook.

---

## Inhaltsverzeichnis

1. [Schnellstart](#schnellstart)
2. [Docker Compose Deployment](#docker-compose-deployment)
3. [Kubernetes Deployment](#kubernetes-deployment)
4. [Helm Chart](#helm-chart)
5. [Monitoring (Prometheus + Grafana)](#monitoring-prometheus--grafana)
6. [Cost Alerting](#cost-alerting)
7. [Runbook](#runbook)
8. [Security](#security)
9. [Healthchecks & Readiness](#healthchecks--readiness)

---

## Schnellstart

```bash
# Lokal via Docker Compose (Proxy + Monitoring):
docker compose --profile all up -d

# Grafana aufrufen:
open http://localhost:3000   # admin / fusion (default)

# Nur den Proxy (ohne Monitoring):
docker compose up litellm -d

# Kosten-Check:
devbox run cost-alert --dry-run
```

---

## Docker Compose Deployment

### Profile

Die `docker-compose.yml` unterstützt drei Profile:

| Profil | Services | Ports |
|--------|----------|-------|
| *(default)* | `litellm` (Proxy) | 4000 |
| `fusion` | `fusion` (Full Runtime) | 4000 |
| `monitoring` | `metrics-exporter`, `prometheus`, `grafana` | 9091, 9090, 3000 |
| `all` | Alle Services | alle |

### Kommandos

```bash
# Proxy nur:
docker compose up litellm -d
docker compose ps
docker compose logs -f litellm

# Monitoring starten:
docker compose --profile monitoring up -d
docker compose --profile monitoring ps

# Alles zusammen:
docker compose --profile all up -d

# Cleanup:
docker compose --profile all down -v
```

### Resource Limits

Alle Services haben CPU/Memory-Limits gesetzt. Bei Leistungsproblemen in `docker-compose.yml` anpassen:

```yaml
deploy:
  resources:
    limits:
      cpus: "2.0"
      memory: "1g"
    reservations:
      cpus: "0.5"
      memory: "256m"
```

### Logging

JSON-File Driver mit Rotation (10 MB max pro File, 3 Files):

```yaml
logging:
  driver: "json-file"
  options:
    max-size: "10m"
    max-file: "3"
```

### Umgebungsvariablen

Setze folgende Variablen in deiner Shell-Umgebung oder in einer `.env`-Datei (nicht ins Repo committen):

```bash
export COMMANDCODE_API_KEY=...
export OPENROUTER_API_KEY=...        # optional
export LITELLM_MASTER_KEY=sk-fusion-local-master  # default
export GRAFANA_ADMIN_USER=admin       # default
export GRAFANA_ADMIN_PASSWORD=fusion  # default
```

---

## Kubernetes Deployment

### Manifests (plain k8s)

```bash
# Namespace erstellen (optional)
kubectl create namespace fusion

# Secrets setzen
kubectl create secret generic fusion-secrets \
  --from-literal=COMMANDCODE_API_KEY=... \
  --from-literal=OPENROUTER_API_KEY=... \
  -n fusion

# Manifeste deployen
kubectl apply -f k8s/ -n fusion

# Status prüfen
kubectl get pods -n fusion
kubectl get svc -n fusion

# Proxy testen (Port-Forward)
kubectl port-forward svc/fusion-litellm 4000:4000 -n fusion
curl http://localhost:4000/health
```

### Metriken abrufen (K8s)

```bash
kubectl port-forward svc/fusion-metrics 9091:9091 -n fusion
curl http://localhost:9091/metrics
```

---

## Helm Chart

### Installation

```bash
# Repository clonen (Chart ist lokal)
cd fusion/

# Mit custom Values installieren:
helm install fusion ./helm/fusion \
  --namespace fusion \
  --create-namespace \
  --set secrets.commandcodeApiKey=... \
  --set secrets.openrouterApiKey=...

# Mit HPA:
helm install fusion ./helm/fusion \
  --namespace fusion \
  --set autoscaling.enabled=true \
  --set secrets.commandcodeApiKey=...
```

### Upgrade

```bash
helm upgrade fusion ./helm/fusion \
  --namespace fusion \
  --set litellm.replicas=2
```

### Deinstallation

```bash
helm uninstall fusion -n fusion
kubectl delete namespace fusion
```

### Values-Übersicht

| Key | Default | Beschreibung |
|-----|---------|-------------|
| `litellm.replicas` | `1` | Proxy Replikas |
| `litellm.resources.limits.cpu` | `2` | CPU-Limit |
| `litellm.resources.limits.memory` | `1Gi` | Memory-Limit |
| `metrics.replicas` | `1` | Metrics Exporter Replikas |
| `metrics.refreshInterval` | `15` | Metrik-Refresh (Sekunden) |
| `autoscaling.enabled` | `false` | HPA aktivieren |
| `autoscaling.maxReplicas` | `5` | Max Pods bei HPA |
| `secrets.commandcodeApiKey` | `""` | **Pflicht**: CommandCode API-Key |
| `secrets.openrouterApiKey` | `""` | Optional: OpenRouter Key |

---

## Monitoring (Prometheus + Grafana)

### Architektur

```
fusion_runs.jsonl  →  metrics-exporter (:9091)  →  Prometheus (:9090)  →  Grafana (:3000)
```

Der Exporter liest `fusion_runs.jsonl` alle 15 Sekunden und exposed Prometheus-Metriken unter `/metrics`:

| Metrik | Typ | Beschreibung |
|--------|-----|-------------|
| `fusion_runs_total` | Gauge | Gesamtzahl Runs |
| `fusion_total_cost_usd` | Gauge | Gesamtkosten |
| `fusion_avg_cost_usd` | Gauge | Durchschnittskosten |
| `fusion_avg_latency_s` | Gauge | Durchschnittliche Latenz |
| `fusion_success_rate` | Gauge | Erfolgsrate (0-1) |
| `fusion_ensemble_rate` | Gauge | Ensemble-Rate (0-1) |
| `fusion_rule_based_rate` | Gauge | Rule-Based-Rate (0-1) |
| `fusion_daily_cost_usd` | Gauge | Kosten letzte 24h |
| `fusion_daily_runs_total` | Gauge | Runs letzte 24h |
| `fusion_daily_error_rate` | Gauge | Error-Rate letzte 24h |
| `fusion_runs_by_complexity{complexity=}` | Gauge | Runs pro Komplexität |
| `fusion_avg_cost_by_complexity{complexity=}` | Gauge | Avg Cost pro Komplexität |
| `fusion_avg_latency_by_complexity{complexity=}` | Gauge | Avg Latency pro Komplexität |
| `fusion_runs_by_category{category=}` | Gauge | Runs pro Kategorie |
| `fusion_avg_cost_by_category{category=}` | Gauge | Avg Cost pro Kategorie |

### Grafana Dashboard

Das Dashboard "Fusion — Cost & Performance" wird automatisch provisioniert (UID: `fusion-dashboard`).

Enthaltene Panels:
- **Overview:** Daily Cost, Success Rate, Ensemble Rate, Avg Latency, Runs by Complexity/Category (pie charts)
- **Cost & Latency:** Avg Cost by Complexity (bar), Avg Latency by Complexity (bar)
- **Errors:** Daily Error Rate (gauge), Rule-Based Rate (stat), Avg Cost by Category (bar)

Zugang: `http://localhost:3000` (admin / fusion)

### Prometheus Alerts

Definiert in `monitoring/alerts.yml`:

| Alert | Bedingung | Severity |
|-------|-----------|----------|
| `DailyCostHigh` | 24h-Kosten > $5.00 | warning |
| `DailyCostCritical` | 24h-Kosten > $25.00 | critical |
| `HighErrorRate` | Fehlerrate > 10% | warning |
| `LowSuccessRate` | Erfolgsrate < 70% | warning |
| `NoRecentRuns` | Keine Runs in 4h | warning |
| `ExporterDown` | Metrics Exporter nicht erreichbar | critical |

Aktuell sind keine Alertmanager-Ziele konfiguriert (siehe `prometheus.yml`). Für Produktion:
```bash
# Alertmanager hinzufügen in monitoring/prometheus.yml:
alerting:
  alertmanagers:
    - static_configs:
        - targets: ["alertmanager:9093"]
```

---

## Cost Alerting

### Lokal (devbox)

```bash
# Täglichen Kosten-Check (via devbox):
devbox run cost-alert

# Mit benutzerdefiniertem Schwellwert:
devbox run cost-alert --threshold 10.0 --critical 50.0

# Mit Slack-Webhook:
export COST_ALERT_WEBHOOK_URL="https://hooks.slack.com/services/..."
devbox run cost-alert

# Dry-Run (zeigt an, was passieren würde):
devbox run cost-alert --dry-run --threshold 5.0
```

### Cron-Job (Linux/macOS)

```bash
# Alle 6 Stunden prüfen:
0 */6 * * * cd /path/to/fusion && devbox run cost-alert --webhook $COST_ALERT_WEBHOOK_URL
```

### Kubernetes CronJob

```yaml
apiVersion: batch/v1
kind: CronJob
metadata:
  name: fusion-cost-check
spec:
  schedule: "0 */6 * * *"
  jobTemplate:
    spec:
      template:
        spec:
          containers:
            - name: cost-check
              image: fusion-workflow:latest
              command: ["python", "-m", "fusion.scripts.cost_alert"]
              env:
                - name: COST_ALERT_WEBHOOK_URL
                  valueFrom:
                    secretKeyRef:
                      name: fusion-secrets
                      key: COST_ALERT_WEBHOOK_URL
          restartPolicy: OnFailure
```

### Webhook-Formate

Der Alert-Support unterstützt automatisch:
- **Slack:** Payload mit `attachments[].color` + `mrkdwn_in`
- **Generic:** JSON `{alert, level, threshold, stats}`

Teams/Discord können den generic Payload parsen.

---

## Runbook

### Problem: Proxy antwortet nicht

```bash
# Docker:
docker compose ps litellm
docker compose logs litellm --tail 50

# K8s:
kubectl get pods -n fusion
kubectl logs -n fusion deployment/fusion-litellm --tail 50

# Healthcheck:
curl http://localhost:4000/health
```

**Typische Ursachen:**
- `COMMANDCODE_API_KEY` nicht gesetzt oder abgelaufen
- Rate-Limits erreicht (warten, dann erneut)
- `config/litellm_config.yaml` broken (Syntax prüfen)

### Problem: Hohe Kosten

```bash
# Debug: Stats ansehen
devbox run stats

# Welche Komplexität kostet?
devbox run cost-calibrate

# Temporär auf Low-Budget-Modus:
export DEFAULT_CHEAP_MODEL="commandcode/MiniMaxAI/MiniMax-M3-Free"
export DEFAULT_STRONG_MODEL="commandcode/deepseek/deepseek-v4-flash"
```

### Problem: Metrics Exporter down

```bash
# Docker:
docker compose --profile monitoring ps
docker compose --profile monitoring logs metrics-exporter

# Devbox:
devbox run metrics-exporter
# Dann: curl http://localhost:9091/metrics
```

### Problem: Fusion antwortet sehr langsam

1. Prüfe, ob Ensemble unnötig für einfache Prompts genutzt wird: `devbox run stats`
2. Classifier Confidence prüfen: `devbox run classify-demo "dein prompt"`
3. Ggf. Rule-Based-Pre-Filter erweitern (in `src/fusion/config.py`)

### Backup / Wiederherstellung

```bash
# Runs sichern:
cp fusion_runs.jsonl fusion_runs_$(date +%Y%m%d).jsonl

# Prompts sichern:
cp -r prompts/ prompts_backup_$(date +%Y%m%d)/
```

---

## Security

### API-Keys

- **Niemals** API-Keys in `docker-compose.yml`, Helm-Values oder Code committen.
- In Docker: Keys via Shell-Environment (`export`). Docker Compose liest `${VAR}` aus der Shell.
- In K8s: Keys immer als `Secret` (nicht ConfigMap).
- `.env`-Dateien sind tabu (siehe CLAUDE.md Regel 8). Keys kommen ins Shell-Profil.
- `LITELLM_MASTER_KEY` in Produktion durch starken Zufallswert ersetzen.

### Netzwerk

- Proxy (Port 4000) nur intern oder mit Authentifizierung exponieren.
- Grafana (3000) und Prometheus (9090) sind standardmäßig mit Basis-Auth (admin/fusion) geschützt — in Produktion ändern.
- Metrics Exporter (9091) sollte nicht öffentlich sein. Bei K8s mit `ClusterIP` betreiben.

### Prompt-Daten

- `fusion_runs.jsonl` enthält Klartext-Prompts und Antworten. Als sensitiv behandeln.
- In Produktion: Volume mit `emptyDir` (kurzlebig) oder verschlüsseltem PersistentVolume.
- Aufräumen: `> fusion_runs.jsonl` löscht alle Runs (neue werden angehängt).

### Docker-Image

- Multi-Stage-Build in `Dockerfile`: Builder (uv) → Runtime (python:3.12-slim)
- Keine Dev-Dependencies im Production-Image.
- Regelmäßiges Rebuild für Sicherheitspatches.

---

## Healthchecks & Readiness

| Service | Endpoint | Intervall | Timeout | Retries |
|---------|----------|-----------|---------|---------|
| LiteLLM | `GET /health` | 30s | 5s | 3 |
| Metrics Exporter | `GET /health` | 15s | 3s | 2 |
| Prometheus | `GET /-/healthy` | 15s | 5s | 3 |
| Grafana | `GET /api/health` | 15s | 5s | 3 |

Docker Compose: `start_period: 10s` (gibt dem Container Zeit zum Starten).
Kubernetes: `initialDelaySeconds` analog.

```bash
# Alle Healthchecks prüfen:
docker compose --profile all ps --format "table {{.Name}}\t{{.Status}}"
```

---

## Checkliste: Vor dem Go-Live

- [ ] `COMMANDCODE_API_KEY` in Produktion gesetzt
- [ ] `LITELLM_MASTER_KEY` durch starken Wert ersetzt
- [ ] `GRAFANA_ADMIN_PASSWORD` geändert
- [ ] Prometheus-Retention (`--storage.tsdb.retention.time`) auf gewünschten Zeitraum gesetzt (default 30d)
- [ ] Alertmanager oder Cost-Webhook für Cost-Alerting konfiguriert
- [ ] `fusion_runs.jsonl` Persistent-Volume in K8s (falls History wichtig)
- [ ] `docker compose --profile all up -d` erfolgreich getestet
- [ ] `devbox run cost-alert` läuft ohne Fehler
- [ ] Grafana Dashboard lädt und zeigt Daten
- [ ] Keine API-Keys in Config-Files oder Git

---

Siehe auch: [PLAN.md](../PLAN.md) (Slice 15), [INTEGRATION.md](./INTEGRATION.md) (Proxy-Integration), [CLAUDE.md](../CLAUDE.md) (Projekt-Regeln).
