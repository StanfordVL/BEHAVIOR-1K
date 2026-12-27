import unittest

from bddl.parsing import gen_natural_language_conditions


class NaturalLanguageTest(unittest.TestCase):
    def test_compound_name_in_quantified_goal(self):
        goal = [
            "forall",
            ["?wicker_basket.n.01", "-", "wicker_basket.n.01"],
            ["inside", "?candle.n.01_12", "?wicker_basket.n.01"],
        ]
        self.assertEqual(
            gen_natural_language_conditions([goal]),
            ["for every wicker_basket,\n    candle12 is inside the wicker_basket"],
        )

    def test_compound_room_and_numbered_object(self):
        conditions = [
            ["inroom", "coffee_table.n.01_2", "living_room"],
            ["open", "?packing_box.n.02"],
        ]
        self.assertEqual(
            gen_natural_language_conditions(conditions),
            ["coffee_table2 is inroom the living_room", "the packing_box is open"],
        )
