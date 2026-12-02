import json
import sqlite3
import unittest

from app.config import Settings
from app.services.container import build_services
from core import LLMUnavailableError
from scripts.seed_mock_documents import SEED_FIELDS_PATH, seed_mock_documents
from tests.support import ALLOWED_VIN, STS_FIELDS, FakeLLM, tmp_dir


class SeedMockDocumentsTest(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(storage_dir=tmp_dir() / "storage")
        self.llm = FakeLLM()

    def open_services(self, *, migrate_db=True):
        services = build_services(self.settings, llm=self.llm, migrate_db=migrate_db)
        self.addCleanup(services.close)
        return services

    def test_seed_indexes_every_vehicle_and_can_be_repeated(self):
        initial = self.open_services()
        scanned = initial.documents.confirm("СТС", STS_FIELDS, "original-scan", 0.9)["document"]
        services = self.open_services(migrate_db=False)
        source = json.loads((self.settings.mock_data_dir / "vehicles.json").read_text(encoding="utf-8"))
        seed_fields = json.loads(SEED_FIELDS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(set(source), set(seed_fields))
        for vehicle in services.external.dump_state()["vehicles"].values():
            self.assertNotIn("document_fields", vehicle)

        self.assertEqual(seed_mock_documents(services), (len(source), 0))
        self.llm.embed_error = LLMUnavailableError("Ollama недоступна")
        self.assertEqual(seed_mock_documents(services), (0, len(source)))

        rows = services.documents.repo.list_all()
        self.assertEqual(len(rows), len(source) + 1)
        self.assertEqual(services.documents.get(scanned["id"]), scanned)
        self.assertEqual({row.vin for row in rows}, set(source))
        for row in rows:
            with self.subTest(vin=row.vin, doc_id=row.id):
                self.assertEqual(row.document_type, "СТС")
                self.assertEqual(row.vehicle_model, source[row.vin]["name"])
                self.assertEqual(row.embedding_model, self.llm.embedding_model)
                self.assertTrue(row.embedding.any())
                if row.id != scanned["id"]:
                    for field, value in seed_fields[row.vin].items():
                        self.assertEqual(row.fields[field], value)

    def test_seed_resumes_after_embedding_failure(self):
        services = self.open_services()
        embed = self.llm.embed

        def embed_until_failure(text):
            if ALLOWED_VIN in text:
                return embed(text)
            raise LLMUnavailableError("Ollama недоступна")

        self.llm.embed = embed_until_failure
        with self.assertRaisesRegex(ValueError, "Ollama недоступна"):
            seed_mock_documents(services)
        rows = services.documents.repo.list_all()
        self.assertEqual([row.vin for row in rows], [ALLOWED_VIN])

        self.llm.embed = embed
        created, skipped = seed_mock_documents(services)
        self.assertEqual(skipped, 1)
        self.assertEqual(created + skipped, len(services.documents.repo.list_all()))

    def test_existing_mode_does_not_create_or_migrate_database(self):
        with self.assertRaises(sqlite3.OperationalError):
            self.open_services(migrate_db=False)
        self.assertFalse(self.settings.db_path.exists())

        self.settings.storage_dir.mkdir()
        self.settings.db_path.touch()
        with self.assertRaisesRegex(sqlite3.DatabaseError, "Версия схемы БД 0"):
            self.open_services(migrate_db=False)
        self.assertEqual(self.settings.db_path.stat().st_size, 0)
