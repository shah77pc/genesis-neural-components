"""Synthetic-input component tests; no dataset or checkpoint required."""
import importlib
import unittest

import torch

from genesis.config import Config
from genesis.cortical_column import CorticalSheet
from genesis.gridworld import GridWorld, EMPTY, WALL, FOOD, FIRE, NOVEL, LEFT, RIGHT, UP, STAY
from genesis.hippocampus import Hippocampus
from genesis.memory import WorkingMemory
from genesis.neuron import LIFPopulation
from genesis.neuromodulators import NeuromodulatoryField
from genesis.oscillations import Oscillations
from genesis.predictive_coding import PredictiveCodingHierarchy
from genesis.synapse import SynapticMatrix
from genesis.thalamus import Thalamus
from genesis.world_model import WorldModel


class TestGenesisCore(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(device="cpu", seed=42)

    def test_all_released_modules_import(self):
        for name in ("config", "utils", "neuron", "synapse", "cortical_column",
                     "gridworld", "hippocampus", "memory", "oscillations",
                     "predictive_coding", "neuromodulators", "world_model", "thalamus"):
            importlib.import_module("genesis." + name)

    def test_firing_reset_and_refractory(self):
        c = Config(refractory_period=3)
        pop = LIFPopulation(2, c)
        self.assertEqual(pop.step(torch.tensor([1.1, 0.0])).tolist(), [1.0, 0.0])
        self.assertEqual(float(pop.v[0]), c.v_reset)
        for _ in range(3):
            self.assertEqual(float(pop.step(torch.ones(2) * 2)[0]), 0.0)
        self.assertEqual(float(pop.step(torch.ones(2) * 2)[0]), 1.0)

    def test_population_resize(self):
        pop = LIFPopulation(3, self.cfg)
        pop.grow(2)
        self.assertEqual(pop.n, 5)
        self.assertEqual(tuple(pop.v.shape), (5,))
        pop.keep(torch.tensor([0, 3, 4]))
        self.assertEqual(pop.n, 3)
        self.assertEqual(tuple(pop.refrac.shape), (3,))

    def test_dopamine_eligibility_and_mask(self):
        mask = torch.tensor([[False, False], [True, False]])
        syn = SynapticMatrix(2, self.cfg, mask)
        syn.w[1, 0] = 0.2
        syn.stdp(torch.tensor([1.0, 0.0]))
        syn.stdp(torch.tensor([0.0, 1.0]))
        after_pair = float(syn.w[1, 0])
        self.assertGreater(after_pair, 0.2)
        self.assertGreater(float(syn.eligibility[1, 0]), 0.0)
        syn.dopamine(1.0)
        self.assertGreater(float(syn.w[1, 0]), after_pair)
        self.assertEqual(float(syn.eligibility[1, 0]), 0.0)
        self.assertTrue(torch.all(syn.w[~mask] == 0))

    def test_synaptic_homeostasis_sign(self):
        mask = torch.tensor([[False, True], [True, False]])
        syn = SynapticMatrix(2, self.cfg, mask)
        syn.w[:] = mask.float() * 0.25
        syn.homeostasis(torch.tensor([0.0, self.cfg.target_firing_rate * 3]))
        self.assertGreater(float(syn.w[0, 1]), 0.25)
        self.assertLess(float(syn.w[1, 0]), 0.25)
        self.assertTrue(torch.all(syn.w[~mask] == 0))
        self.assertTrue(torch.all((syn.w >= 0) & (syn.w <= 1)))

    def test_hippocampal_sparse_recall(self):
        hip = Hippocampus(self.cfg, n_input=12, code_size=32, k_active=5)
        first = torch.eye(12)[0]
        second = torch.eye(12)[1]
        ep = hip.store(first, timestamp=10, salience=0.7)
        hip.store(second, timestamp=20, salience=0.4)
        self.assertEqual(int(ep.pattern.sum()), 5)
        recalled, score = hip.complete(first)
        self.assertIs(recalled, ep)
        self.assertAlmostEqual(score, 1.0, places=5)
        self.assertEqual(ep.recall_count, 1)

    def test_working_memory_capacity_decay(self):
        c = Config(working_memory_slots=2, working_memory_decay_seconds=0.03)
        wm = WorkingMemory(c)
        for i in range(3):
            wm.store(torch.eye(3)[i], salience=0.5 + i * 0.1)
        self.assertEqual(wm.load, 2)
        self.assertEqual(float(wm.active_drive(3)[0]), 0.0)
        for _ in range(10):
            wm.step()
        self.assertEqual(wm.load, 0)

    def test_gridworld_synthetic_rewards_and_walls(self):
        w = GridWorld(self.cfg, width=7, height=7)
        w.grid = [[EMPTY] * 7 for _ in range(7)]
        w.agent_pos = (3, 3)
        w.grid[3][2], w.grid[3][4], w.grid[2][3] = WALL, FOOD, FIRE
        self.assertEqual(w.step(LEFT).position, (3, 3))
        self.assertEqual(w.step(RIGHT).reward, 1.0)
        w.agent_pos = (3, 3)
        self.assertEqual(w.step(UP).pain, 1.0)
        field = w.visual_field().reshape(25, 6)
        self.assertTrue(torch.all(field.sum(dim=1) == 1))

    def test_modulation_and_oscillator_ranges(self):
        field = NeuromodulatoryField(5, baseline=0.5, decay=0.9, diffusion=0.1)
        field.inject(torch.tensor([2]), 1.0)
        self.assertGreater(float(field.field[2]), 0.5)
        field.step()
        self.assertLess(float(field.field[2]), 1.5)
        self.assertGreater(float(field.field[1]), 0.5)
        osc = Oscillations(self.cfg)
        for _ in range(100):
            state = osc.step(0.7)
            self.assertLessEqual(abs(state.gamma), 1.0)
            self.assertTrue(0 <= state.theta_gamma_coupling <= 1)

    def test_thalamus_and_predictive_coding_dimensions(self):
        th = Thalamus(self.cfg, n_input=8)
        input_pattern = torch.eye(8)[0]
        gated = th.gate(input_pattern, arousal=0.5)
        self.assertEqual(tuple(gated.shape), (8,))
        self.assertGreater(float(gated[0]), 0.0)
        h = PredictiveCodingHierarchy(self.cfg, level_sizes=[8, 4, 2])
        result = h.step(input_pattern)
        self.assertEqual(len(result["level_errors"]), 2)
        self.assertEqual(tuple(result["top_repr"].shape), (2,))
        self.assertTrue(torch.isfinite(h.top_down_prediction()).all())

    def test_world_model_repeated_input(self):
        model = WorldModel(self.cfg, n_sensory=8, n_concept=4)
        pattern = torch.tensor([1., 0., 1., 0., 1., 0., 1., 0.])
        concept = torch.zeros(4)
        measurements = [model.predict_and_compare(pattern, concept).error for _ in range(8)]
        self.assertLess(measurements[-1], measurements[0])
        self.assertTrue(all(b <= a for a, b in zip(measurements, measurements[1:])))

    def test_small_cortical_sheet_steps(self):
        c = Config(initial_neurons=12, initial_columns=3, neurons_per_column=4, seed=42)
        sheet = CorticalSheet(c)
        self.assertEqual(sheet.n_neurons, 12)
        for _ in range(12):
            spikes = sheet.step(torch.ones(12) * 1.1)
            sheet.learn()
            sheet.observe_columns(spikes)
            self.assertEqual(tuple(spikes.shape), (12,))
            self.assertTrue(torch.all((spikes == 0) | (spikes == 1)))
        self.assertTrue(torch.isfinite(sheet.synapses.w).all())


if __name__ == "__main__":
    unittest.main()
