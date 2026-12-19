"""Part 09 verification tests: Cognitive Twin Decision Episodes, Simulation, Comparison & Calibration."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings  # noqa: E402
from app.db.database import DatabaseManager  # noqa: E402
from app.dependencies import (  # noqa: E402
    _cached_database_manager,
    _cached_learning_manager,
    _cached_pcm_engine,
    _cached_session_manager,
)
from app.main import create_app  # noqa: E402
from app.personalization.cognitive_twin import (  # noqa: E402
    CognitiveTwinEngine,
    is_cognitive_twin_simulation_query,
)
from app.personalization.memory_manager import MemoryManager  # noqa: E402
from app.personalization.pcm_consolidator import PersonalCognitiveModelEngine  # noqa: E402
from app.personalization.profile_manager import ProfileManager  # noqa: E402
from app.personalization.schemas import (  # noqa: E402
    DecisionEpisodeCreateRequest,
    TwinCompareActualRequest,
    TwinSimulateRequest,
)


class Part09CognitiveTwinTests(unittest.TestCase):
    def test_episodes_simulation_domain_isolation_calibration_and_restart(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
                db_path = Path(tmpdir) / "part09_twin.db"
                db1 = DatabaseManager(db_path)
                await db1.initialize()
                try:
                    pm1 = ProfileManager(db1)
                    await pm1.ensure_seeded()
                    mm1 = MemoryManager(db1)
                    pcm1 = PersonalCognitiveModelEngine(db1, pm1, mm1)
                    twin1 = CognitiveTwinEngine(db1, pm1, mm1, pcm1)

                    # Query intent detection
                    self.assertTrue(
                        is_cognitive_twin_simulation_query("How do you think I would approach this decision?")
                    )
                    self.assertTrue(
                        is_cognitive_twin_simulation_query("How might I react if the investment failed?")
                    )
                    self.assertFalse(is_cognitive_twin_simulation_query("What is the weather in Bengaluru?"))

                    # Persist domain-scoped decision episode strictly in 'trading'
                    ep = await twin1.create_episode(
                        DecisionEpisodeCreateRequest(
                            domain="trading",
                            situation="Mid-cap breakout stalled at resistance with rising volume.",
                            user_objective="Protect capital while preserving upside",
                            constraints=["Max 1.5% account risk"],
                            available_alternatives=["Hold through pullback", "Exit 50% at breakeven", "Full exit"],
                            decision="Exit 50% and move stop-loss to entry.",
                            user_stated_reasons="Bound downside risk while checking follow-through.",
                            risk_considered="Gap-down overnight risk",
                            expected_outcome="Controlled drawdown",
                        )
                    )
                    self.assertEqual(ep.domain, "trading")

                    # Trading simulation retrieves real trading episode & separates uncertainty
                    sim_tr = await twin1.simulate_decision(
                        TwinSimulateRequest(
                            scenario="An earnings swing trade drops 2% right after entry; how would I approach this?",
                            domain="trading",
                            use_llm=False,
                        )
                    )
                    self.assertTrue(sim_tr.is_prediction_not_fact)
                    self.assertTrue(any("exit 50%" in ex.lower() for ex in sim_tr.supporting_historical_examples))
                    self.assertGreaterEqual(len(sim_tr.uncertainties), 1)
                    self.assertGreaterEqual(len(sim_tr.alternative_possible_approaches), 2)

                    # Unrelated software_engineering domain must NOT cite trading episode
                    sim_se = await twin1.simulate_decision(
                        TwinSimulateRequest(
                            scenario="Should I migrate our FastAPI monolith to microservices?",
                            domain="software_engineering",
                            use_llm=False,
                        )
                    )
                    self.assertNotIn("exit 50%", json.dumps(sim_se.supporting_historical_examples).lower())
                    self.assertTrue(any("no prior recorded decision episodes" in m.lower() for m in sim_se.missing_information))

                    # Compare prediction vs actual decision -> updates calibration cleanly
                    comp = await twin1.compare_prediction_to_actual(
                        sim_tr.id,
                        TwinCompareActualRequest(
                            actual_decision="Weighed downside risk, checked macro catalysts, and cut half position at stop-loss.",
                            actual_outcome="Saved 1.2% drawdown.",
                            user_explanation="Risk limit triggered first.",
                        ),
                    )
                    assert comp is not None
                    self.assertIsNotNone(comp.prediction_error)
                    cal = await twin1.get_calibration_metrics()
                    self.assertEqual(cal.total_predictions, 2)
                    self.assertEqual(cal.compared_count, 1)
                    self.assertIsNotNone(cal.mean_error)
                finally:
                    await db1.close()

                # Restart recovery verifies episodes, predictions, and calibration survived
                db2 = DatabaseManager(db_path)
                await db2.initialize()
                try:
                    pm2 = ProfileManager(db2)
                    mm2 = MemoryManager(db2)
                    pcm2 = PersonalCognitiveModelEngine(db2, pm2, mm2)
                    twin2 = CognitiveTwinEngine(db2, pm2, mm2, pcm2)
                    eps = await twin2.list_episodes()
                    self.assertGreaterEqual(len(eps), 2)
                    cal2 = await twin2.get_calibration_metrics()
                    self.assertEqual(cal2.total_predictions, 2)
                    self.assertEqual(cal2.compared_count, 1)
                finally:
                    await db2.close()

        asyncio.run(run())

    def test_twin_rest_endpoints(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_file = Path(tmpdir) / "api_part09.db"
            prev_db = os.environ.get("DATABASE_PATH")
            prev_browser = os.environ.get("BROWSER_ENABLED")
            os.environ["DATABASE_PATH"] = str(db_file)
            os.environ["BROWSER_ENABLED"] = "false"
            get_settings.cache_clear()
            _cached_database_manager.cache_clear()
            _cached_session_manager.cache_clear()
            _cached_learning_manager.cache_clear()
            _cached_pcm_engine.cache_clear()
            try:
                app = create_app()
                with TestClient(app) as client:
                    ep_resp = client.post(
                        "/api/profile/twin/episodes",
                        json={
                            "domain": "business",
                            "situation": "Evaluated two SaaS pricing tiers for early customers.",
                            "decision": "Chose predictable annual tier over usage-only pricing.",
                            "risk_considered": "Cashflow predictability",
                        },
                    )
                    self.assertEqual(ep_resp.status_code, 201)

                    sim_resp = client.post(
                        "/api/profile/twin/simulate",
                        json={
                            "scenario": "Should I price my developer tool as flat SaaS or usage-based?",
                            "domain": "business",
                            "use_llm": False,
                        },
                    )
                    self.assertEqual(sim_resp.status_code, 201)
                    pred_id = sim_resp.json()["id"]

                    cmp_resp = client.post(
                        f"/api/profile/twin/predictions/{pred_id}/compare",
                        json={"actual_decision": "Went with flat SaaS pricing with capped tier."},
                    )
                    self.assertEqual(cmp_resp.status_code, 200)

                    cal_resp = client.get("/api/profile/twin/calibration")
                    self.assertEqual(cal_resp.status_code, 200)
                    self.assertEqual(cal_resp.json()["compared_count"], 1)
            finally:
                if prev_db is not None:
                    os.environ["DATABASE_PATH"] = prev_db
                else:
                    os.environ.pop("DATABASE_PATH", None)
                if prev_browser is not None:
                    os.environ["BROWSER_ENABLED"] = prev_browser
                else:
                    os.environ.pop("BROWSER_ENABLED", None)
                get_settings.cache_clear()
                _cached_database_manager.cache_clear()
                _cached_session_manager.cache_clear()
                _cached_learning_manager.cache_clear()
                _cached_pcm_engine.cache_clear()


if __name__ == "__main__":
    unittest.main()
