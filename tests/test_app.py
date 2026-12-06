import os
import tempfile
import unittest
from pathlib import Path
import shutil

# Point DATA_DIR to an isolated temporary directory BEFORE importing app modules
_TEST_TMP = Path(tempfile.mkdtemp(prefix="hyundai_rag_test_"))
os.environ["DATA_DIR"] = str(_TEST_TMP)
os.environ["AUTO_SEED_SAMPLES"] = "false"
os.environ["GEMINI_API_KEY"] = ""
os.environ["JWT_SECRET"] = "test-secret-key-for-unit-tests"

from fastapi.testclient import TestClient  # noqa: E402
from app.main import app  # noqa: E402
from app.database import init_db  # noqa: E402
from app.services.indexing_service import process_document_task  # noqa: E402


class HyundaiAssistantE2ETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(_TEST_TMP, ignore_errors=True)

    def test_01_auth_protection_and_login_flow(self):
        # Protected routes must reject unauthenticated requests
        self.assertEqual(self.client.get("/api/documents").status_code, 401)
        self.assertEqual(
            self.client.post("/api/chat/query", json={"message": "Compare Alcazar and Creta"}).status_code,
            401,
        )
        self.assertEqual(self.client.get("/api/settings").status_code, 401)

        # Register a new consultant user
        reg = self.client.post(
            "/api/auth/register",
            json={
                "email": "reviewer@hyundai.test",
                "full_name": "Test Reviewer",
                "password": "StrongPassword123",
            },
        )
        self.assertEqual(reg.status_code, 201, reg.text)
        reg_data = reg.json()
        self.assertIn("access_token", reg_data)
        self.assertEqual(reg_data["user"]["email"], "reviewer@hyundai.test")

        # Duplicate email blocked
        dup = self.client.post(
            "/api/auth/register",
            json={
                "email": "reviewer@hyundai.test",
                "full_name": "Dup",
                "password": "StrongPassword123",
            },
        )
        self.assertEqual(dup.status_code, 409)

        # Wrong password rejected
        bad_login = self.client.post(
            "/api/auth/login",
            json={"email": "reviewer@hyundai.test", "password": "WrongPassword"},
        )
        self.assertEqual(bad_login.status_code, 401)

        # Valid login succeeds
        good_login = self.client.post(
            "/api/auth/login",
            json={"email": "reviewer@hyundai.test", "password": "StrongPassword123"},
        )
        self.assertEqual(good_login.status_code, 200)
        token = good_login.json()["access_token"]
        me = self.client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.json()["full_name"], "Test Reviewer")

    def _auth_headers(self):
        resp = self.client.post(
            "/api/auth/login",
            json={"email": "reviewer@hyundai.test", "password": "StrongPassword123"},
        )
        token = resp.json()["access_token"]
        return {"Authorization": f"Bearer {token}"}

    def test_02_upload_validation_and_brochure_indexing(self):
        headers = self._auth_headers()

        # Reject non-PDF upload
        bad_upload = self.client.post(
            "/api/documents/upload",
            headers=headers,
            files={"file": ("notes.txt", b"not a pdf", "text/plain")},
        )
        self.assertEqual(bad_upload.status_code, 400)

        # Reject fake PDF header
        fake_pdf = self.client.post(
            "/api/documents/upload",
            headers=headers,
            files={"file": ("fake.pdf", b"NOT_REAL_PDF_CONTENT", "application/pdf")},
        )
        self.assertEqual(fake_pdf.status_code, 400)

        # Upload real Hyundai Alcazar brochure
        alcazar_path = Path(__file__).resolve().parent.parent / "sample_brochures" / "Hyundai_Alcazar_Brochure.pdf"
        self.assertTrue(alcazar_path.exists(), "Sample Alcazar brochure missing")

        with alcazar_path.open("rb") as f:
            up = self.client.post(
                "/api/documents/upload",
                headers=headers,
                files={"file": ("Hyundai_Alcazar_Brochure.pdf", f, "application/pdf")},
                data={"vehicle_model": "Auto-detect"},
            )
        self.assertEqual(up.status_code, 201, up.text)
        doc = up.json()
        self.assertEqual(doc["original_filename"], "Hyundai_Alcazar_Brochure.pdf")

        # TestClient runs BackgroundTasks synchronously; verify indexed state
        fetched = self.client.get(f"/api/documents/{doc['id']}", headers=headers).json()
        self.assertEqual(fetched["status"], "indexed")
        self.assertEqual(fetched["vehicle_model"], "Alcazar")
        self.assertGreater(fetched["page_count"], 0)
        self.assertGreater(fetched["chunk_count"], 10)

        # Verify PDF streaming works
        pdf_resp = self.client.get(f"/api/documents/{doc['id']}/file", headers=headers)
        self.assertEqual(pdf_resp.status_code, 200)
        self.assertEqual(pdf_resp.headers["content-type"], "application/pdf")

    def test_03_seed_remaining_brochures_and_rag_queries(self):
        headers = self._auth_headers()

        # Seed remaining official brochures (Creta, i20, Aura)
        seed_resp = self.client.post("/api/documents/seed-samples", headers=headers)
        self.assertEqual(seed_resp.status_code, 200, seed_resp.text)
        docs = seed_resp.json()
        models = {d["vehicle_model"] for d in docs}
        self.assertTrue({"Alcazar", "Creta", "i20", "Aura"}.issubset(models), f"Found models: {models}")
        for d in docs:
            if d["status"] != "indexed":
                process_document_task(d["id"])
            recheck = self.client.get(f"/api/documents/{d['id']}", headers=headers).json()
            self.assertEqual(recheck["status"], "indexed")

        # 1. Alcazar feature list query
        q1 = self.client.post(
            "/api/chat/query",
            headers=headers,
            json={"message": "Provide a feature list for the Hyundai Alcazar including safety and technology."},
        )
        self.assertEqual(q1.status_code, 200)
        d1 = q1.json()
        conv_id = d1["conversation_id"]
        src_models_1 = {s["vehicle_model"] for s in d1["assistant_message"]["sources"]}
        self.assertIn("Alcazar", src_models_1)

        # 2. Alcazar vs Creta comparison must retrieve BOTH models
        q2 = self.client.post(
            "/api/chat/query",
            headers=headers,
            json={
                "conversation_id": conv_id,
                "message": "Compare Hyundai Alcazar vs Creta across engine specifications, safety, comfort, and technology.",
            },
        )
        self.assertEqual(q2.status_code, 200)
        src_models_2 = {s["vehicle_model"] for s in q2.json()["assistant_message"]["sources"]}
        self.assertIn("Alcazar", src_models_2)
        self.assertIn("Creta", src_models_2)

        # 3. Alcazar variant comparison must retrieve table chunks
        q3 = self.client.post(
            "/api/chat/query",
            headers=headers,
            json={
                "conversation_id": conv_id,
                "message": "Compare across Hyundai Alcazar variants Executive, Prestige, Corporate, Platinum, and Signature.",
            },
        )
        self.assertEqual(q3.status_code, 200)
        sources_3 = q3.json()["assistant_message"]["sources"]
        self.assertTrue(any(s["chunk_type"] == "table" for s in sources_3))

        # 4. i20 vs Aura recommendation must retrieve BOTH i20 and Aura
        q4 = self.client.post(
            "/api/chat/query",
            headers=headers,
            json={
                "message": "Should I choose the Hyundai i20 or Hyundai Aura for city commuting and family trips?",
            },
        )
        self.assertEqual(q4.status_code, 200)
        src_models_4 = {s["vehicle_model"] for s in q4.json()["assistant_message"]["sources"]}
        self.assertIn("i20", src_models_4)
        self.assertIn("Aura", src_models_4)

        # Verify conversation persistence
        convs = self.client.get("/api/chat/conversations", headers=headers).json()
        self.assertGreaterEqual(len(convs), 2)
        detail = self.client.get(f"/api/chat/conversations/{conv_id}", headers=headers).json()
        self.assertEqual(len(detail["messages"]), 6)  # 3 user + 3 assistant


if __name__ == "__main__":
    unittest.main()
