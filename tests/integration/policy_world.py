"""Shared policy-corpus test-world setup."""

import asyncio

from sqlalchemy import Connection

from support_ops.rag.corpus import PolicyCorpus
from support_ops.rag.embeddings import FakeEmbeddingProvider
from support_ops.rag.ingestion import IngestReport, ingest_on_connection


def ingest_policy_world(
    connection: Connection, corpus: PolicyCorpus, fake: FakeEmbeddingProvider
) -> IngestReport:
    return asyncio.run(ingest_on_connection(connection, corpus, fake))
