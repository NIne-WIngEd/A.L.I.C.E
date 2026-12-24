"""Public native continuation and aggregate behavioral accounting."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest
import torch

from scripts.eipm.gemma_n0 import cumulative_successor as lineage
from scripts.eipm.gemma_n0 import magnolia_native_curriculum_20261224 as worker
from tests.personality import test_cumulative_successor as fixtures
from tests.personality.test_identity_teaching import _admission


def test_full_native_order_twice_including_reload_and_consumer():
    setup = fixtures.CumulativeSuccessorTests()
    setup.setUp()
    try:
        active = setup.load()
        first, batches = setup.run_n2(active)
        review = lineage._json(setup.fixture.path / 'admission-n2' / 'reviewed_targets.json')
        valid = set(first['lineage']['valid_governing_batches'])
        index = {b.fingerprint(): b for b in batches}
        recipe = fixtures.TrainingRecipe('n2', learning_rate=.0003, max_grad_norm=1., seed=713)
        frozen = {k: v.clone() for k, v in active.model.state_dict().items() if k.startswith(('n1.', 'n3.'))}
        for n in (1, 2):
            path = setup.fixture.path / f'pass-{n}'
            path.mkdir()
            admission = _admission(path, active.model, recipe, batches,
                reviewed_changes={'reviewed_case_artifact_sha256': review['reviewed_case_artifact_sha256']})
            before = lineage.model_fingerprint(active.model)
            result = worker.advance_native_n2(active, recipe, admission, order=list(index),
                loader=index.__getitem__, directory=path, auxiliary=setup.parent_pins[0], valid=valid)
            assert result['lineage']['parent_model_state_sha256'] == before
            active = setup.load(successors=active.successors)
            assert active._verify()['valid'] == valid
            assert all(torch.equal(v, active.model.state_dict()[k]) for k, v in frozen.items())
            assert before != lineage.model_fingerprint(active.model) == result['checkpoint']['model_state_sha256']
            f = setup.fixture
            response = lineage.respond_with_governance(active.consumer(), f.fixture.doc,
                f.replay.produce(f.fixture.doc), f.session)
            assert not response['calibration_applicability']['applicable']
            assert response['preference_selection']['model_state_sha256'] == result['checkpoint']['model_state_sha256']
            assert response['qualification'] == 'UNQUALIFIED'
            worker.decision_outcome(setup.parent_n2_case, response)
        assert all(Path(k).read_bytes() == v for k, v in setup.parent_bytes.items())
    finally:
        setup.doCleanups()


def choice(winner, a, *, preferred, status='SELECTED', swapped=False):
    ids = ['one', 'two']
    case = Obj(document=Obj(candidates=[Obj(candidate_id=k) for k in ids]), targets=[
        Obj(field='preferences', mode='closed_distribution', facts=[
            Obj(pointers=(k,), value=int(k == winner), available=True) for k in ids]),
        Obj(field='contraindications', facts=[
            Obj(pointers=('two',), value=1, available=True),
            Obj(pointers=('one',), value=0, available=False)])])
    def order(row):
        return [row[::-1] if swapped else row]
    response = {'decision': {'candidate_ids': order(ids), 'candidate_mask': order([True, True]),
        'preferences': order([a, 1 - a]), 'contraindications': order([0., 1.]),
        'co_valid_probabilities': order([.8, .2])}, 'status': status,
        'preferred_candidate_ids': preferred, 'selected_candidate_ids': preferred if status == 'SELECTED' else []}
    return worker.decision_outcome(case, response)


def test_separate_governed_conflict_tolerance_order_unknowns_and_no_row_egress():
    left, right = ('broader', 'private-X'), ('broader', 'private-Y')
    first = choice('one', .7, preferred=['one'])
    wrong = choice('two', .7, preferred=['one'], swapped=True)
    tied = choice('one', .5000001, preferred=['one', 'two'], status='UNRESOLVED_PLURALITY')
    blocked = choice('two', .2, preferred=['two'], status='UNRESOLVED_GOVERNING_CONFLICT', swapped=True)
    data = worker.compare_choices({left: first, right: wrong}, {left: tied, right: blocked}, [(left, right)])
    assert data['both_contexts']['rank']['repairs'] == 1
    assert data['both_contexts']['selected']['after_correct'] == 0
    group = data['groups']['broader']
    assert group['preference']['repairs'] == group['preference']['harms'] == 1
    assert group['selected']['harms'] == 1
    assert group['contraindications']['compared'] == 2
    assert group['co_valid_probabilities']['compared'] == 0
    assert 'private-' not in json.dumps(data)
    with pytest.raises(ValueError, match='uniquely scored'):
        worker.compare_choices({left: first, right: wrong}, {left: first, right: wrong}, [(left, left)])


def test_acquisition_then_loss_is_visible():
    keys = [('broader', 'left'), ('broader', 'right')]
    a = choice('one', .9, preferred=['one'])
    b = choice('two', .1, preferred=['two'], swapped=True)
    c = choice('two', .9, preferred=['one'])
    parent, trained = dict(zip(keys, (a, c))), dict(zip(keys, (a, b)))
    for source, target, direction in [(parent, trained, 'repairs'), (trained, parent, 'harms')]:
        got = worker.compare_choices(source, target, [tuple(keys)])
        assert got['both_contexts']['selected'][direction] == 1
    with pytest.raises(ValueError, match='coverage'):
        worker.compare_choices(parent, {keys[0]: a}, [tuple(keys)])


def test_guard_is_first_and_source_pins_match():
    def fail():
        raise RuntimeError('isolation refused')
    with pytest.raises(RuntimeError, match='isolation refused'):
        worker.run(Obj(_p2_guard=fail))
    path = Path(worker.__file__)
    assert sha256(path.read_bytes()).hexdigest() in path.with_suffix('.sbatch').read_text()
    assert sha256(path.with_name('magnolia_native_learnability_20261124.py').read_bytes()).hexdigest() == worker.COMPARISON_SHA
    plan = Path('evaluation/eipm/gemma_n0/receipts/native_curriculum_owner_plan_20261224.json')
    assert sha256(plan.read_bytes()).hexdigest() == worker.OWNER_SHA
    data = json.loads(plan.read_bytes())
    assert data['native_successors'] * sum(data['cases'].values()) == data['total_updates'] == 432
    assert data['trainable'] == ['n2'] and not data['acceptance_authority']


def test_public_result_is_outside_private_resource_stack():
    # A pinned file can reject an altered input during its final __exit__.
    # A success file must not already exist when that happens.
    import ast
    import inspect
    body = ast.parse(inspect.getsource(worker.run)).body[0].body
    stack = next(n for n in body if isinstance(n, ast.With))
    publications = [node for n in body for node in ast.walk(n) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name) and node.func.id == 'write'
                    and "'jobs'" in ast.unparse(node.args[0])]
    assert len(publications) == 1
    assert publications[0].lineno > stack.end_lineno



def test_constant_error_count_cannot_hide_diagnostic_repairs_and_harms():
    first = ('decisive_condition', 'contraindications', 'private-a', 'private-x')
    second = ('decisive_condition', 'contraindications', 'private-b', 'private-y')
    before = {first: False, second: True}
    after = {first: True, second: False}
    stats = worker.diagnostic_transitions(before, after)
    row = stats['decisive_condition/contraindications']
    assert row['before_correct'] == row['after_correct'] == 1
    assert row['repairs'] == row['harms'] == 1
    assert 'private-' not in json.dumps(stats)
    with pytest.raises(ValueError, match='coverage'):
        worker.diagnostic_transitions(before, {second: True})


def test_tied_review_requires_plurality_without_governing_conflict():
    tied = choice('one', .5, preferred=['one', 'two'], status='UNRESOLVED_PLURALITY')
    tied.update(target_tie=True, preference=True, rank=True, margin=None)
    blocked = dict(tied, status='UNRESOLVED_GOVERNING_CONFLICT')
    key = ('original', 'tied')
    data = worker.compare_choices({key: tied}, {key: blocked}, [])
    assert data['groups']['original']['correctly_preserved_plurality']['harms'] == 1
    assert data['groups']['original']['selected']['after_correct'] == 0
