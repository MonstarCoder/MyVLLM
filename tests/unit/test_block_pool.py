import unittest
from unittest.mock import patch

from myvllm.cache.block_pool import BlockPool


class BlockPoolTest(unittest.TestCase):
    def test_boundary_and_interleaved_reuse(self):
        pool = BlockPool(num_blocks=3, block_size=4)
        self.assertEqual(pool.append(0, position=0, num_tokens=3), (0, 1, 2))
        self.assertEqual(pool.append(1, position=0, num_tokens=2), (4, 5))
        self.assertEqual(pool.append(0, position=3, num_tokens=1), (3,))
        self.assertEqual(pool.num_free_blocks, 1)
        snapshot = pool.block_table(0)
        self.assertEqual(pool.append(0, position=4, num_tokens=1), (8,))
        self.assertEqual(snapshot, (0,))
        self.assertEqual(pool.block_table(0), (0, 2))
        self.assertEqual([pool.slot_at(0, i) for i in range(5)], [0, 1, 2, 3, 8])
        self.assertEqual(pool.num_free_blocks, 0)

        pool.release(0)
        pool.release(0)
        self.assertEqual(pool.num_free_blocks, 2)
        with self.assertRaises(KeyError):
            pool.slot_at(0, 0)
        self.assertEqual(pool.append(2, position=0, num_tokens=6), (0, 1, 2, 3, 8, 9))
        self.assertEqual(pool.block_table(1), (1,))
        self.assertEqual(pool.slot_at(1, 1), 5)
        pool.release(1)
        pool.release(2)
        self.assertEqual(pool.num_free_blocks, 3)

    def test_capacity_failure_preserves_tail_and_free_blocks(self):
        pool = BlockPool(num_blocks=3, block_size=4)
        pool.append(0, position=0, num_tokens=3)
        pool.append(1, position=0, num_tokens=1)
        with self.assertRaises(MemoryError):
            pool.append(0, position=3, num_tokens=6)
        self.assertEqual(pool.block_table(0), (0,))
        self.assertEqual(pool.num_free_blocks, 1)
        with self.assertRaises(IndexError):
            pool.slot_at(0, 3)
        with self.assertRaises(MemoryError):
            pool.append(2, position=0, num_tokens=5)
        with self.assertRaises(KeyError):
            pool.block_table(2)
        self.assertEqual(pool.slot_at(1, 0), 4)
        self.assertEqual(pool.num_free_blocks, 1)

        pool.release(1)
        slots = pool.append(0, position=3, num_tokens=6)
        self.assertEqual(slots, (3, 8, 9, 10, 11, 4))
        self.assertEqual(slots, tuple(pool.slot_at(0, i) for i in range(3, 9)))

    def test_mapping_failure_leaves_allocation_unpublished(self):
        pool = BlockPool(num_blocks=3, block_size=2)
        pool.append(0, position=0, num_tokens=1)
        for request_id, position in ((0, 1), (1, 0)):
            with patch("myvllm.cache.block_pool._slot", side_effect=MemoryError("injected")):
                with self.assertRaisesRegex(MemoryError, "injected"):
                    pool.append(request_id, position=position, num_tokens=3)
        self.assertEqual(pool.block_table(0), (0,))
        with self.assertRaises(KeyError):
            pool.block_table(1)
        self.assertEqual(pool.num_free_blocks, 2)
        self.assertEqual(pool.append(0, position=1, num_tokens=3), (1, 2, 3))

    def test_rejects_gaps_overlaps_and_invalid_sizes(self):
        for num_blocks, block_size in ((0, 4), (2, 0), (2, 1.5)):
            with self.subTest(num_blocks=num_blocks, block_size=block_size), self.assertRaises(ValueError):
                BlockPool(num_blocks=num_blocks, block_size=block_size)
        pool = BlockPool(num_blocks=1, block_size=1)
        for pos, count in ((1, 1), (-1, 1), (0, 0), (0, -1), (0, 1.5)):
            with self.subTest(pos=pos, count=count), self.assertRaises(ValueError):
                pool.append(0, position=pos, num_tokens=count)
        self.assertEqual(pool.append(0, position=0, num_tokens=1), (0,))
        with self.assertRaises(ValueError):
            pool.append(0, position=0, num_tokens=1)
        with self.assertRaises(IndexError):
            pool.slot_at(0, -1)
        self.assertEqual(pool.slot_at(0, 0), 0)
