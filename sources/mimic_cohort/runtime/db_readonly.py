"""Connections are supplied at runtime by the credentialed researcher."""
import os
import psycopg

def connect(database):
    key = {"mimic":"TBI_MIMIC_DSN","eicu":"TBI_EICU_DSN"}[database]
    return psycopg.connect(os.environ[key], connect_timeout=8,
                         options="-c default_transaction_read_only=on")
