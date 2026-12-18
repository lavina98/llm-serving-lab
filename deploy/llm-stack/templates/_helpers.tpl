{{- define "llm.labels" -}}
app.kubernetes.io/part-of: {{ .Release.Name }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
{{- end }}

{{- define "llm.probe" -}}
httpGet: {path: /health, port: http}
timeoutSeconds: 3
periodSeconds: {{ .periodSeconds }}
failureThreshold: {{ .failureThreshold }}
{{- end }}
