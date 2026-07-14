{{/*
Expand the name of the chart.
*/}}
{{- define "fusion.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
*/}}
{{- define "fusion.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name (include "fusion.name" .) | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}

{{/*
Common labels
*/}}
{{- define "fusion.labels" -}}
helm.sh/chart: {{ include "fusion.name" . }}-{{ .Chart.Version | replace "+" "_" }}
{{ include "fusion.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels
*/}}
{{- define "fusion.selectorLabels" -}}
app.kubernetes.io/name: {{ include "fusion.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}
