#!/bin/sh
# Runs once, when the database volume is first created (postgres image's /docker-entrypoint-initdb.d).
# Creates the least-privilege role used only by NL2SQL; the migrations grant it SELECT on the nl2sql views.
set -e
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
     -v ro_user="$SKILLSCOPE_READONLY_USER" -v ro_password="$SKILLSCOPE_READONLY_PASSWORD" <<'SQL'
SELECT format('CREATE ROLE %I LOGIN PASSWORD %L', :'ro_user', :'ro_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'ro_user') \gexec
SQL
