"""Full native N2 continuation from 577714 under the original scientific checkout.

Two independently reloadable successors, each covering the complete reviewed
order. All model, authority, optimizer and consumer operations use the original
native implementations. No experimental weights or privileged N1 corrections.
"""
import gc
import importlib.util
import json
import math
import os
import stat
import sys
from collections import Counter
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

ROOT = Path('/homes/01/mxrayan/rayan-compute')
REV = '333fcd0c8239fc81a6459b13d53bbe592b33fda6'
GUARD = 'f5822c3657b246a5b232f42bddf93b8026bda0b6a7e573835c1cd8c90136c1e4'
NAME = 'rayan-native-curriculum-20261224'
ORIGINAL_NAME = 'rayan-cumulative-learning-r3-20261015'
PLAN_SHA = '57145c3e0dab55644f55d0d4e3d533a0241bfd84d55821fcc3d711a059a84ee7'
SUMMARY_SHA = '6e92df79abe4a13a17d6c4e92bb275db8250ad5e1d3de79d4c2006a1388e4533'
READBACK_SHA = 'd1eb676108a800f81e603ea45c7ba0b77298d88984ee0f4966cf68789efd5839'
READBACK_RECEIPT = '12ee55ddefe518a5f817023109aa17e32725e65ed6ef699e6e9e5af89eac3949'
ANALYZER_SHA = '8e0982e758ad81d735c474101fdd2e271d4dee3e124d33fc7f1e129e0c50b6c7'
CURRENT_MODEL_SHA = '9f3de2e625f267a080f2bc0c2632442dfee88fc4e1f45dead09a80692c5ea8b9'
OWNER_SHA = '139972076a9cdda12b93e7d9f04aa77e03da8135ccdf3622e5f53529a40294f3'
COMPARISON_SHA = '3e0c08225e819a3cc91653f579cd03bd9ec714270c9b41e7873946bbf2b7e83f'
LIVE_CUSTODY_SHA = '7bde912edf49ffd1227f47d2bbf77068d6c0d79c7f65159b9e49a36522505533'
BROADER_PRIMARY_SPEC_SHA = 'eda4a181c569c9715494d7f1dada2b193520d4631edd20e83b7a9da7330d8503'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def report_failure(error):
    """A failed public reporter must not expose the original private exception."""
    try:
        live_path = ROOT/'jobs'/(NAME+'-live.py')
        require(sha256(live_path.read_bytes()).hexdigest() == LIVE_CUSTODY_SHA,
                'failure reporter helper pin changed')
        live_api = module('paired_comparison_failure_report', live_path)
        report = {'state': 'NATIVE_CURRICULUM_REFUSED',
                  'exception_chain': live_api.public_exception_chain(error)}
    except BaseException as reporter_error:
        report = {'state': 'NATIVE_CURRICULUM_REFUSED',
                  'exception_type': type(error).__name__,
                  'reporter_exception_type': type(reporter_error).__name__,
                  'public_reporter_available': False}
    print(json.dumps(report), flush=True)


def write(path, value):
    with path.open('xb') as stream:
        stream.write(canonical(value) + b'\n')
    return sha256(path.read_bytes()).hexdigest()


def verify_seal(value):
    require(sha256(canonical({k: v for k, v in value.items() if k != 'receipt_sha256'})).hexdigest()
            == value['receipt_sha256'], 'retained receipt seal changed')
    return value


def advance_native_n2(construction, recipe, admission, *, order, loader, directory, auxiliary, valid):
    """One complete native admission. Keep N1 and historical N3 intact."""
    require(recipe.phase == 'n2' and not recipe.adapt_n1, 'N2 only')
    require(order and len(order) == len(set(order)) and set(order) <= set(valid),
            'continuation must use distinct, retained N2 teaching')
    result = construction.run_phase(
        recipe, admission, batch_loader=loader, epochs=1, destination=directory/'checkpoint',
        lineage_destination=directory/'successor-lineage.protected.json',
        retained_parent_batches=tuple(sorted(valid)), superseded_parent_batches={},
        objective_transfer=auxiliary)
    checkpoint, lineage = result['checkpoint'], result['lineage']
    require(checkpoint['step'] == len(order) and
            [e['teaching_batch_sha256'] for e in checkpoint['events']] == list(order),
            'native optimization did not follow the complete reviewed order')
    require(set(lineage['valid_governing_batches']) == set(valid) and
            lineage['updated_stages'] == ['n2'] and lineage['preserved_stages'] == ['n1', 'n3'] and
            lineage['objective_initial_state_sha256'] == lineage['objective_final_state_sha256'] and
            lineage['optimizer_continuation'] == 'NEW_ADMISSION_FRESH_ADAMW',
            'retained teaching, governor or objective changed')
    return result


def decision_outcome(case, response):
    """Score what the actual consumer did. Never resolve its ties ourselves."""
    decision = response['decision']
    ids = decision['candidate_ids'][0]
    values = decision['preferences'][0]
    require(len(ids) == len(set(ids)) == len(values) and
            set(ids) == {entry.candidate_id for entry in case.document.candidates}
            and all(math.isfinite(v) and 0 <= v <= 1 for v in values),
            'candidate inventory or preference invalid')
    valid = {name for name, allowed in zip(ids, decision['candidate_mask'][0]) if allowed}
    targets = [t for t in case.targets if t.field == 'preferences']
    facts = {fact.pointers[0]: fact.value for target in targets for fact in target.facts if fact.available}
    status = response['status']
    info = {'status': status, 'scored': False, 'binary': {}}
    for field in ('co_valid_probabilities', 'contraindications'):
        predictions = dict(zip(ids, decision[field][0]))
        info['binary'][field] = {f.pointers[0]: (predictions[f.pointers[0]] >= .5) == bool(f.value)
            for t in case.targets if t.field == field for f in t.facts if f.available and f.value in (0, 1)}
    if len(targets) != 1 or targets[0].mode != 'closed_distribution' or not facts or set(facts) != valid:
        return info
    expected = {key for key, val in facts.items() if val == max(facts.values())}
    actual = {key: val for key, val in zip(ids, values) if key in valid}
    top = {key for key, val in actual.items() if val == max(actual.values())}
    preferred = set(response['preferred_candidate_ids'])
    selected = set(response['selected_candidate_ids'])
    rivals = [v for key, v in actual.items() if key not in expected]
    margin = min(actual[k] for k in expected) - max(rivals) if rivals else None
    info.update(scored=True, rank=top == expected, preference=preferred == expected,
                selected=status == 'SELECTED' and selected == expected, margin=margin,
                target_tie=len(expected) > 1)
    return info


def transitions(before, after):
    require(before.keys() == after.keys(), 'cannot compare different coverage')
    return {'compared': len(before), 'before_correct': sum(before.values()),
            'after_correct': sum(after.values()),
            'repairs': sum(not before[k] and after[k] for k in before),
            'harms': sum(before[k] and not after[k] for k in before)}


def diagnostic_transitions(before, after):
    require(before.keys() == after.keys() and before, 'diagnostic fact coverage changed')
    groups = sorted({key[:2] for key in before})
    return {'/'.join(group): transitions(
                {k: v for k, v in before.items() if k[:2] == group},
                {k: v for k, v in after.items() if k[:2] == group})
            for group in groups}


def compare_choices(before, after, pair_keys):
    """Publish aggregates only. Keep individual decisions and provenance private."""
    require(before.keys() == after.keys() and before, 'incomplete outcome coverage')
    groups = {}
    for group in sorted({k[0] for k in before}):
        keys = [k for k in before if k[0] == group]
        counts = {'cases': len(keys), 'before_status': dict(Counter(before[k]['status'] for k in keys)),
                  'after_status': dict(Counter(after[k]['status'] for k in keys))}
        for field in ('rank', 'preference', 'selected'):
            counts[field] = transitions(*({k: rows[k][field] for k in keys if rows[k]['scored']}
                                          for rows in (before, after)))
        counts['unscored'] = len(keys) - counts['rank']['compared']
        counts['target_ties'] = sum(after[k].get('target_tie', False) for k in keys)
        counts['correctly_preserved_plurality'] = transitions(*({
            k: rows[k]['preference'] and rows[k]['status'] == 'UNRESOLVED_PLURALITY'
            for k in keys if rows[k].get('target_tie', False)} for rows in (before, after)))
        for field in ('co_valid_probabilities', 'contraindications'):
            counts[field] = transitions(*({(k, c): ok for k in keys for c, ok in rows[k]['binary'][field].items()}
                                          for rows in (before, after)))
        for name, rows in [('before', before), ('after', after)]:
            margins = [rows[k]['margin'] for k in keys if rows[k].get('margin') is not None]
            counts[name + '_target_minus_strongest_rival'] = {
                'compared': len(margins), 'mean': math.fsum(margins) / len(margins) if margins else None}
        groups[group] = counts
    paired = {}
    covered = [k for pair in pair_keys for k in pair]
    require(len(covered) == 2 * len(pair_keys) == len(set(covered)) and
            set(covered) == {k for k in before if k[0] == 'broader'} and
            all(before[k]['scored'] and after[k]['scored'] for k in covered),
            'complete, uniquely scored broader pairs required')
    for field in ('rank', 'preference', 'selected'):
        paired[field] = transitions(*({pair: all(rows[k][field] for k in pair) for pair in pair_keys}
                                       for rows in (before, after)))
    return {'groups': groups, 'both_contexts': paired, 'independent_qualification': False}


def run(namespace):
    isolation = namespace._p2_guard()  # FIRST: before any private path/stat/hash/read.
    require(__debug__, 'optimized execution disables required checks')
    os.umask(0o077)
    sys.dont_write_bytecode = True
    code = namespace._bounded_path(os.environ['PERSONALITY_REPO_ROOT'], ROOT, file=False)
    namespace._clean_code(code, REV)
    assert sha256(Path(namespace.__file__).read_bytes()).hexdigest() == GUARD
    overlay = namespace._bounded_path(str(ROOT/'rayan-personality/runs/public-forward-576598/processor-deps'), ROOT, file=False)
    sys.path[:0] = [str(overlay), str(code)]
    import torch
    import PIL
    import torchvision
    import transformers
    assert (torch.__version__, PIL.__version__, torchvision.__version__, transformers.__version__) == ('2.7.1+cu118', '11.3.0', '0.22.1+cu118', '5.17.0')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from src.alice_personality.n1.manifest_structure_audit import _PinnedFile
    from src.alice_personality.n1 import compiler, raw_inference_lineage as raw
    from src.alice_personality.identity.codec import CognitiveFrameDocument, fingerprint
    from src.alice_personality.identity.consumer import CheckpointPin
    from src.alice_personality.identity.feature_producer import FrozenFrameProducer
    from src.alice_personality.identity.feature_store import FrozenFeatureStore
    from src.alice_personality.gemma_n0.preparation import verify_prepared
    from src.alice_personality.teaching.cases import ReviewedTeachingCase
    from src.alice_personality.teaching.contracts import TrainingRecipe
    from src.alice_personality.teaching.materialize import materialize_case
    from src.alice_personality.teaching.lineage import verify_allocation, validate_allocation
    from src.alice_personality.teaching.objectives import IdentityObjectives
    from src.alice_personality.teaching.trainer import model_fingerprint
    from transformers import AutoProcessor
    helper = module('unchanged_cumulative_scientific_construction', code/'scripts/eipm/gemma_n0/construct_personality.py')
    overlay_sha = helper.inventory(overlay)
    output = ROOT/'rayan-personality/private-compile'/(NAME+'-'+os.environ['SLURM_JOB_ID'])
    output.mkdir(mode=0o700)
    output = namespace._bounded_path(str(output), ROOT, file=False)

    with ExitStack() as stack:
        held = []

        def pin(path, digest, limit=64*1024**2):
            path = namespace._bounded_path(str(path), ROOT, file=True)
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
            value = stack.enter_context(_PinnedFile(path, digest, limit))
            held.append(value)
            value.stream.seek(0)
            return value

        def jpin(path, digest):
            return raw._json(pin(path, digest).stream.read())

        def lines(value):
            value.stream.seek(0)
            return [raw._json(line) for line in value.stream]

        # Startup isolation cleanup has already run. This separately pinned
        # predicate verifies live isolation without closing the files we own.
        live_path = ROOT/'jobs'/(NAME+'-live.py')
        pin(live_path, LIVE_CUSTODY_SHA)
        live_api = module('native_curriculum_live_custody', live_path)
        live_api.verify_active_namespace(namespace, isolation)

        plan_path = ROOT/'rayan-personality/private-inputs'/ORIGINAL_NAME/'owner-cumulative-run.protected.json'
        plan_sha = PLAN_SHA
        plan = jpin(plan_path, plan_sha)
        assert plan['schema'] == 'alice-personality-owner-cumulative-run-v1'
        assert plan['owner'] == 'mxrayan' and plan['purpose'] == 'development_construction'
        assert plan['private_gradient_authorized'] is True and plan['acceptance_authority'] is False
        assert plan['epochs'] == {'n1': 1, 'n2': 1} and plan['expected_updates'] == {'n1': 178, 'n2': 216}
        assert plan['cpu_threads'] == 1 == int(os.environ['SLURM_CPUS_PER_TASK'])
        assert all(plan[key] is False for key in ('n3_updates_authorized', 'n0_approved', 'owner_fidelity_approved', 'full_personality_complete', 'flora_work'))
        worker_sha = sha256(Path(__file__).read_bytes()).hexdigest()
        assert sha256(namespace._bounded_path(str(ROOT/'jobs/rayan-cumulative-learning-r3-20261015.py'), ROOT, file=True).read_bytes()).hexdigest() == plan['worker_sha256']
        summary = verify_seal(jpin(ROOT/'jobs/rayan-cumulative-learning-r3-20261015.json', SUMMARY_SHA))
        readback = verify_seal(jpin(ROOT/'jobs/rayan-cumulative-results-20261018.json', READBACK_SHA))
        assert readback['receipt_sha256'] == READBACK_RECEIPT and readback['job_id'] == 578457
        assert readback['source_summary_sha256'] == SUMMARY_SHA and readback['source_plan_sha256'] == PLAN_SHA
        assert readback['complete_native_lineage_verified'] is True and readback['all_472_response_seals_verified'] is True
        assert readback['new_private_gradient_steps'] == 0 and readback['valid_batch_count'] == 394
        assert summary['job_id'] == 577714 and summary['owner_run_plan_sha256'] == PLAN_SHA
        assert summary['phase_updates'] == {'n1': 178, 'n2': 216}
        source_output = namespace._bounded_path(str(ROOT/'rayan-personality/private-compile/rayan-cumulative-learning-r3-577714'), ROOT, file=False)
        analyzer_path = namespace._bounded_path(str(ROOT/'jobs/rayan-cumulative-results-20261018-analysis.py'), ROOT, file=True)
        pin(analyzer_path, ANALYZER_SHA)
        analyzer = module('phase_attribution_pinned_analysis', analyzer_path)
        public_paths = {}
        loaded = {}
        # Preserve the old scientific package; inject only exact separately pinned helpers.
        for filename in ('governed_response.py', 'cumulative_successor.py', 'cumulative_bindings.py', 'connected_voice_references.py', 'n0_semantic_contrasts.py', 'conditional_successor_report.py', 'cumulative_recovery.py'):
            public_path = namespace._bounded_path(str(ROOT/'jobs'/('rayan-20261015-r3-'+filename)), ROOT, file=True)
            assert sha256(public_path.read_bytes()).hexdigest() == plan['helper_sha256'][filename]
            public_paths[filename] = public_path
            loaded[filename] = module('scripts.eipm.gemma_n0.'+filename[:-3], public_path)
        successor_api, binding_api = loaded['cumulative_successor.py'], loaded['cumulative_bindings.py']
        original_plan = jpin(ROOT/'rayan-personality/private-inputs/rayan-primary-governing-single-thread-20261008/owner-connected-run.protected.json', '09ea1efff8dcb62e7c0b391ec8fe00a30204691aea93f01cf84a72625ffb2f2b')
        selection = jpin(ROOT/'rayan-personality/private-inputs'/ORIGINAL_NAME/'case-selection.protected.json', plan['selection_file_sha256'])
        assert selection['parent_model_state_sha256'] == plan['parent_model_state_sha256']

        packets = {}
        for packet_name in ('original', 'conditional', 'broader', 'voice'):
            reference = plan['packets'][packet_name]
            directory = original_plan['packet_directory'] if packet_name == 'original' else reference['directory']
            root = namespace._bounded_path(directory, ROOT, file=False)
            index = jpin(root/'packet-index.protected.json', reference['index_sha256'])
            assert selection['packet_index_file_sha256'][packet_name] == reference['index_sha256']
            inputs = {name: pin(root/name, digest) for name, digest in index['files'].items()}
            artifacts = index['artifact_sha256']
            protocol = jpin(root/'annotation-protocol.protected.json', artifacts['annotation_protocol'])
            review = jpin(root/('primary-review.protected.json' if packet_name in ('broader', 'voice') else 'author-review.protected.json'), artifacts['review_record'])
            assert protocol['other_teacher_used'] is False and protocol['source_complete_authoring_sha256'] == helper.SOURCE_CONTEXT_SHA
            assert review['annotation_protocol_sha256'] == artifacts['annotation_protocol']
            if 'teacher_spec_sha256' in protocol:
                jpin(root/'teacher-spec.protected.json', protocol['teacher_spec_sha256'])
            allocation = raw._json(inputs['construction-allocation.protected.json'].stream.read())
            validate_allocation(allocation)
            doc_rows = lines(inputs['target-free-documents.protected.jsonl'])
            assert all(set(row) == {'document_id', 'split', 'document'} for row in doc_rows)
            all_documents = {row['document_id']: CognitiveFrameDocument.from_mapping(row['document']) for row in doc_rows}
            assert len(all_documents) == len(doc_rows)
            assert {name: doc.sha256 for name, doc in all_documents.items()} == index['document_sha256']
            case_rows = lines(inputs['reviewed-teaching-cases.protected.jsonl'])
            cases = {case.case_id: case for case in map(ReviewedTeachingCase.from_mapping, case_rows)}
            assert len(cases) == len(case_rows)
            assert {name: case.sha256 for name, case in cases.items()} == index['case_sha256']
            assert all(case.split == 'TRAIN' and case.phase in ('n1', 'n2') and case.source_class == 'governed_identity_targets' and dict(case.artifact_sha256) == artifacts for case in cases.values())
            documents = all_documents if packet_name == 'original' else {row['document_id']: all_documents[row['document_id']] for row in doc_rows if row['split'] == 'TRAIN'}
            assert all(case.document.sha256 in {doc.sha256 for doc in documents.values()} for case in cases.values())
            packets[packet_name] = dict(index=index, cases=cases, documents=documents, all_documents=all_documents, doc_rows=doc_rows, artifacts=artifacts, protocol=protocol, review=review, allocation=allocation)
        original = packets['original']
        assert len(original['cases']) == 80 and len(original['documents']) == 60
        assert [row for row in original['doc_rows'] if row['split'] == 'CALIBRATION_TRAIN'] == [row for row in packets['conditional']['doc_rows'] if row['split'] == 'CALIBRATION_TRAIN']
        store, config, session, bindings, profile = helper.restore_completed_features(original_plan['completed_features'], documents=original['documents'], source_package_sha256=original['artifacts']['source_package'], prepared_receipt_file_sha256=original['artifacts']['prepared_receipt'], read_pinned_json=jpin, bounded_directory=lambda path: namespace._bounded_path(path, ROOT, file=False))
        assert (config.provider_state_count, config.provider_width) == (49, 3840)
        original.update(store=store, session=session, bindings=bindings, replay=FrozenFrameProducer.replay(store, config, session, expected_session_sha256=session['receipt_sha256']))
        checkpoints = tuple(CheckpointPin(**value) for value in plan['parent_checkpoints'])
        for checkpoint in checkpoints:
            namespace._bounded_path(checkpoint.path, ROOT, file=False)
        construction = successor_api.CumulativeSuccessor.load(config, checkpoints, device='cpu')
        assert model_fingerprint(construction.model) == plan['parent_model_state_sha256']
        verified = construction._verify()
        manifests = verified['manifests']
        source_artifacts = manifests[-1]['binding']['artifacts']
        common = {key: original['artifacts'][key] for key in ('source_package', 'compiled_receipt', 'prepared_receipt')}
        assert all(all(packet['artifacts'][key] == value for key, value in common.items()) for packet in packets.values())
        for key, value in common.items():
            assert source_artifacts[key]['file_sha256'] == value
            pin(source_artifacts[key]['path'], value, raw.MAX_ARCHIVE_BYTES if key == 'source_package' else 64*1024**2)
        compiled = namespace._bounded_path(helper.COMPILED, ROOT, file=False)
        compiled_receipt = compiler.verify_compiled(compiled, expected_source_archive_sha256=common['source_package'], expected_receipt_sha256=helper.COMPILE_SEAL)
        originals_list = lines(pin(helper.SOURCE_CONTEXT, helper.SOURCE_CONTEXT_SHA))
        originals = {row['draft_workitem']['record_id']: row for row in originals_list}
        assert len(originals) == len(originals_list) == 2556
        family_rows = [raw._json(line) for line in (compiled/'split_families.jsonl').read_bytes().splitlines()]
        voice_families = loaded['connected_voice_references.py'].connected_voice_reference_families(family_rows, originals, expected_voice_count=96)
        for name, packet in packets.items():
            for document in packet['all_documents'].values():
                helper.verify_reference_families(document, packet['allocation'], voice_families if name == 'voice' else family_rows, originals, packet['protocol'])
            for case in packet['cases'].values():
                verify_allocation(case.lineage, tuple(entry.record for entry in case.document.sources), case.split, packet['allocation'])
        merged = binding_api.merge_allocations([packet['allocation'] for packet in packets.values()])
        allocation_path = output/'construction-allocation.protected.json'
        allocation_sha = write(allocation_path, merged)
        for name in ('conditional', 'broader', 'voice'):
            packet = packets[name]
            reference = plan['completed_features'][name]
            feature_summary = jpin(reference['summary_path'], reference['summary_file_sha256'])
            assert sha256(canonical({k: v for k, v in feature_summary.items() if k != 'receipt_sha256'})).hexdigest() == feature_summary['receipt_sha256'] == reference['summary_receipt_sha256']
            assert feature_summary['state'] == 'REAL_FEATURES_MATERIALIZED_UNADMITTED' and feature_summary['private_gradient_steps'] == 0
            assert feature_summary['packet_index_file_sha256'] == plan['packets'][name]['index_sha256']
            root = namespace._bounded_path(reference['directory'], ROOT, file=False)
            session = jpin(root/'feature-session.protected.json', feature_summary['closed_session_file_sha256'])
            bindings = jpin(root/'frame-bindings.protected.json', feature_summary['frame_bindings_file_sha256'])
            store = FrozenFeatureStore.open(namespace._bounded_path(str(root/'feature-store'), ROOT, file=False), expected_manifest_sha256=feature_summary['feature_store_manifest_sha256'])
            assert store.manifest['source_package_sha256'] == common['source_package']
            assert session['prepared_receipt_file_sha256'] == common['prepared_receipt'] and session['receipt_sha256'] == feature_summary['closed_session_sha256']
            assert set(bindings) == set(packet['documents']) and len(packet['cases']) == feature_summary['materialized_case_count']
            assert {binding['binding_sha256'] for binding in bindings.values()} == set(session['frame_binding_sha256'])
            packet.update(store=store, session=session, bindings=bindings, replay=FrozenFrameProducer.replay(store, config, session, expected_session_sha256=session['receipt_sha256']))
        preparation = verify_prepared(source_artifacts['prepared_receipt']['path'])
        processor = AutoProcessor.from_pretrained(preparation['snapshot_path'], local_files_only=True, trust_remote_code=False)
        costs = {name: helper.token_cost_profile(list(packet['documents'].values()), processor.tokenizer, layers=49, width=3840, max_tokens=preparation['model_geometry']['max_position_embeddings']) for name, packet in packets.items()}
        estimate = 48*1024**3 + 12*max(cost['largest_padded_frame_value_bytes'] for cost in costs.values())
        helper.verify_memory_allocation(plan['memory_budget_bytes'], estimate, os.environ['SLURM_MEM_PER_NODE'])
        write(output/'token-cost-profiles.protected.json', costs)
        del processor
        gc.collect()

        lineages = tuple(successor_api.SuccessorPin(str(source_output/phase/'successor-lineage.protected.json'), digest)
            for phase, digest in zip(('n1', 'n2'), summary['successor_lineage_file_sha256']))
        assert len(lineages) == 2
        for value in lineages: pin(value.path, value.file_sha256)
        intermediate = successor_api.CumulativeSuccessor.load(config, checkpoints, successors=lineages[:1], device='cpu')
        final = successor_api.CumulativeSuccessor.load(config, checkpoints, successors=lineages, device='cpu')
        final_verified = final._verify()
        intermediate_verified = intermediate._verify()
        assert len(final_verified['valid']) == 394 and len(intermediate_verified['valid']) == 218
        assert model_fingerprint(final.model) == summary['model_state_sha256']
        assert [pin.manifest_sha256 for pin in final_verified['checkpoints']][-2:] == [summary['phase_checkpoint_manifest_sha256'][phase] for phase in ('n1', 'n2')]
        models = {'parent': construction, 'after_n1': intermediate, 'successor': final}
        model_states = {tag: model_fingerprint(value.model) for tag, value in models.items()}
        assert model_states['parent'] == summary['parent_model_state_sha256']
        assert all(torch.equal(value, intermediate.model.state_dict()[key]) for key, value in construction.model.state_dict().items() if key.startswith(('n2.', 'n3.')))
        assert all(torch.equal(value, final.model.state_dict()[key]) for key, value in intermediate.model.state_dict().items() if key.startswith(('n1.', 'n3.')))

        def materialize(packet_name, case):
            packet = packets[packet_name]
            produced = packet['replay'].produce(case.document)
            expected = next(binding for key, binding in packet['bindings'].items() if packet['documents'][key].sha256 == case.document.sha256)
            assert produced.binding == expected
            verify_allocation(case.lineage, tuple(entry.record for entry in case.document.sources), 'TRAIN', merged)
            return materialize_case(case, produced, packet['session'], config, expected_case_sha256=case.sha256, expected_artifact_sha256=packet['artifacts'], family_splits=packet['allocation']).batch

        class OriginalBatches(Mapping):
            def __iter__(self): return iter(original['cases'])
            def __len__(self): return len(original['cases'])
            def __getitem__(self, key): return materialize('original', original['cases'][key])

        scope = binding_api.bind_parent_scope(selection, original['cases'], OriginalBatches(), manifests)
        assert len(scope['retained_parent_batches']) == 42 and len(scope['superseded_parent_batches']) == 38
        first_lineage = intermediate_verified['receipts'][0]
        assert set(scope['retained_parent_batches']) == set(first_lineage['retained_parent_batches'])
        assert scope['superseded_parent_batches'] == first_lineage['superseded_parent_batches']
        write(output/'parent-case-batch-binding.protected.json', scope)
        phase_data = {}
        selected_cases = set()
        for phase, manifest in zip(('n1', 'n2'), final_verified['manifests'][-2:]):
            assert manifest['phase'] == phase
            selected_rows = selection['phase_case_selection'][phase]
            selected = [(row['packet'], packets[row['packet']]['cases'][row['case_id']]) for row in selected_rows]
            assert len(selected) == plan['expected_updates'][phase]
            assert len({(name, case.case_id) for name, case in selected}) == len(selected)
            assert all(case.phase == phase and case.sha256 == row['case_sha256'] for (_, case), row in zip(selected, selected_rows))
            expected = {(name, case.case_id) for name, packet in packets.items() if name != 'original' for case in packet['cases'].values() if case.phase == phase}
            expected |= {('original', row['case_id']) for row in selection['retained_original_cases'] if row['phase'] == phase}
            assert {(name, case.case_id) for name, case in selected} == expected
            selected_cases |= expected
            target_pin = manifest['binding']['artifacts']['reviewed_targets']
            reviewed = jpin(target_pin['path'], target_pin['file_sha256'])
            assert reviewed['reviewed_case_artifact_sha256'] == {case.sha256: dict(case.artifact_sha256) for _, case in selected}
            assert len(reviewed['reviewed_batches']) == len(selected)
            arguments = dict(manifest['recipe']); arguments['betas'] = tuple(arguments['betas'])
            recipe = TrainingRecipe(**arguments); recipe.validate()
            assert recipe.phase == phase and recipe.adapt_n1 is False
            assert manifest['recipe'] == next(value['recipe'] for value in manifests if value['phase'] == phase)
            phase_data[phase] = {'recipe': recipe, 'reviewed': reviewed}
        assert len(selected_cases) == 394
        _, _, auxiliary = successor_api._checkpoint(config, intermediate_verified['checkpoints'][-1])
        objectives = IdentityObjectives(config.learned_width)
        objectives.load_state_dict(auxiliary, strict=True)
        objectives.requires_grad_(False); objectives.eval()
        assert model_fingerprint(final.model) == CURRENT_MODEL_SHA
        assert fingerprint(auxiliary) == final_verified['receipts'][-1]['objective_final_state_sha256']


        owner = jpin(ROOT/'jobs'/(NAME+'-owner-plan.json'), OWNER_SHA)
        assert owner['schema'] == 'alice-personality-native-curriculum-continuation-v1'
        assert owner['owner'] == 'mxrayan' and owner['private_gradient_authorized'] is True
        assert owner['source_plan_sha256'] == PLAN_SHA and owner['source_summary_sha256'] == SUMMARY_SHA
        assert owner['model_state_sha256'] == CURRENT_MODEL_SHA and owner['trainable'] == ['n2']
        assert owner['native_successors'] == 2 and owner['expected_updates_per_pass'] == 216
        assert owner['natural_only'] and not owner['acceptance_authority']
        assert owner['comparison_code_sha256'] == COMPARISON_SHA
        comparison_path = ROOT/'jobs/rayan-native-learnability-20261124.py'
        pin(comparison_path, COMPARISON_SHA)
        comparison = module('retained_pair_measurements', comparison_path)
        assert packets['broader']['protocol']['original_primary_spec_sha256'] == BROADER_PRIMARY_SPEC_SHA
        assert packets['broader']['review']['reviewed_policy_count'] == 40
        assert packets['broader']['review']['calibration_or_diagnostic_rows_used'] is False
        recipe = phase_data['n2']['recipe']
        assert recipe.learning_rate == .0003 and recipe.max_grad_norm == 1.
        print(json.dumps({'stage': 'native_source_and_plan_verified', 'model_state_sha256': CURRENT_MODEL_SHA,
                          'owner_plan_sha256': OWNER_SHA, 'new_updates': 0}), flush=True)

        # Current saved endpoints are reusable only after exact complete rebinding.
        baseline_meta = summary['successor_full_governed_responses']
        baseline_response_bytes = pin(source_output/'successor-governed-responses.protected.jsonl',
                                     baseline_meta['file_sha256'], 256*1024**2).stream.read()
        baseline_objective_bytes = pin(source_output/'successor-all-reviewed-objectives.protected.jsonl',
                                      baseline_meta['all_reviewed_objective_file_sha256']).stream.read()
        baseline_responses = [raw._json(line) for line in baseline_response_bytes.splitlines()]
        baseline_index = {(r['packet'], r['document_id']): r for r in baseline_responses}
        assert len(baseline_index) == len(baseline_responses) == 236
        baseline_objectives = [raw._json(line) for line in baseline_objective_bytes.splitlines()]
        expected_documents, expected_batches, batch_by_case = {}, {}, {}
        baseline_broader, baseline_choices = {}, {}
        for packet_name, packet in packets.items():
            for name, document in packet['documents'].items():
                produced = packet['replay'].produce(document)
                assert produced.binding == packet['bindings'][name]
                binding = produced.binding
                expected_documents[(packet_name, name)] = {
                    'document_sha256': document.sha256, 'frame_sha256': binding['frame_sha256'],
                    'feature_binding_sha256': binding['binding_sha256'],
                    'closed_session_sha256': packet['session']['receipt_sha256']}
                prior = baseline_index[(packet_name, name)]['response']
                # Reuse the complete native baseline already published by 577714
                # and revalidated by 578457. Full source/frame/session/checkpoint
                # rebinding below is mandatory; no fresh inference is claimed.
                for case in packet['cases'].values():
                    if case.document.sha256 != document.sha256 or (packet_name, case.case_id) not in selected_cases:
                        continue
                    verify_allocation(case.lineage, tuple(entry.record for entry in case.document.sources), 'TRAIN', merged)
                    batch = materialize_case(case, produced, packet['session'], config,
                        expected_case_sha256=case.sha256, expected_artifact_sha256=packet['artifacts'],
                        family_splits=packet['allocation']).batch
                    digest = batch.fingerprint()
                    assert digest not in expected_batches and digest not in scope['superseded_parent_batches']
                    assert phase_data[case.phase]['reviewed']['reviewed_batches'][digest] == {
                        'split': 'TRAIN', 'case_ids': list(batch.case_ids),
                        'source_family_ids': [list(value) for value in batch.source_family_ids],
                        'construction_lineage_sha256': fingerprint(batch.lineage)}
                    expected_batches[digest] = {'packet': packet_name, 'case_id': case.case_id,
                                               'case_sha256': case.sha256, 'phase': case.phase}
                    batch_by_case[(packet_name, case.case_id)] = digest

                    if case.phase == 'n2':
                        baseline_choices[(packet_name, case.case_id)] = decision_outcome(case, prior)
                        if packet_name == 'broader':
                            baseline_broader[case.case_id] = prior['decision']
                    del batch
                del produced
                gc.collect()
                print(json.dumps({'stage': 'completed_baseline_source_rebinding',
                    'documents_completed': len(expected_documents), 'documents_total': 236,
                    'bound_objectives': len(expected_batches), 'objective_total': 394,
                    'new_private_gradient_steps': 0}), flush=True)
        assert len(expected_documents) == 236 and len(expected_batches) == 394
        assert set(expected_batches) == set(final_verified['valid'])
        baseline_recovery = loaded['cumulative_recovery.py'].recover_parent_measurements(
            baseline_response_bytes, baseline_objective_bytes, response_sha256=baseline_meta['file_sha256'],
            objective_sha256=baseline_meta['all_reviewed_objective_file_sha256'],
            expected_documents=expected_documents, expected_batches=expected_batches,
            parent_model_sha256=CURRENT_MODEL_SHA,
            parent_checkpoint_sha256=[value.manifest_sha256 for value in final_verified['checkpoints']])
        selected_n2 = [(row['packet'], packets[row['packet']]['cases'][row['case_id']])
                       for row in selection['phase_case_selection']['n2']]
        n2_digests = [batch_by_case[(name, case.case_id)] for name, case in selected_n2]
        assert len(n2_digests) == len(set(n2_digests)) == 216
        assert set(n2_digests) == set(phase_data['n2']['reviewed']['reviewed_batches'])
        pairs = comparison.source_pairs([case for name, case in selected_n2 if name == 'broader'], packets['broader']['allocation'])

        order = phase_data['n2']['reviewed']['batch_order']['TRAIN']
        assert len(order) == 216 and set(order) == set(n2_digests)
        assert Counter(name for name, case in selected_n2) == owner['cases']
        n2_lookup = {batch_by_case[(name, case.case_id)]: (name, case) for name, case in selected_n2}
        pair_keys = [(('broader', left.case_id), ('broader', right.case_id)) for left, right in pairs]
        initial = compare_choices(baseline_choices, baseline_choices, pair_keys)
        assert initial['both_contexts']['rank']['after_correct'] == 0
        assert initial['groups']['broader']['rank']['after_correct'] == 25
        assert baseline_recovery['count'] == 236 and baseline_recovery['measured_case_count'] == 394
        assert len(baseline_choices) == 216
        from src.alice_personality.teaching.trainer import ArtifactPin, TeachingAdmission, current_code_hashes
        from src.alice_personality.teaching.contracts import AUTH_SCHEMA

        def custody_guard():
            live_api.verify_active_namespace(namespace, isolation)
            for value in held:
                assert raw._file_state(os.fstat(value.stream.fileno())) == raw._file_state(value.descriptor_before)
                assert raw._file_state(raw._archive_path(value.path).stat()) == raw._file_state(value.before)
            assert sha256(live_path.read_bytes()).hexdigest() == LIVE_CUSTODY_SHA
            assert sha256(comparison_path.read_bytes()).hexdigest() == COMPARISON_SHA
            assert sha256(Path(__file__).read_bytes()).hexdigest() == worker_sha

        # Independent live copy. Keep all three inherited states for closure.
        active = successor_api.CumulativeSuccessor.load(config, checkpoints, successors=lineages, device='cpu')
        assert model_fingerprint(active.model) == CURRENT_MODEL_SHA
        # Reuse the original failed-condition store. Diagnostic facts never enter admissions.
        def sealed(path, expected):
            path = namespace._bounded_path(str(path), ROOT, file=True)
            payload = path.read_bytes()
            value = jpin(path, sha256(payload).hexdigest())
            assert sha256(canonical({key: item for key, item in value.items() if key != 'receipt_sha256'})).hexdigest() == value['receipt_sha256'] == expected
            return value

        diagnostic_summary = sealed(ROOT/'jobs/rayan-n0-authentic-20261011.json', 'f0164851db42959919095c92ea020ef49471a1590e50670b0924ea9b95ca0624')
        diagnostic_root = namespace._bounded_path(str(ROOT/'rayan-personality/private-inputs/rayan-n0-semantic-20261011'), ROOT, file=False)
        diagnostic_index = jpin(diagnostic_root/'n0-probe-index.protected.json', diagnostic_summary['protected_input_index_sha256'])
        diagnostic_rows = lines(pin(diagnostic_root/'target-free-documents.protected.jsonl', diagnostic_index['files']['target-free-documents.protected.jsonl']))
        diagnostic_bindings = jpin(diagnostic_root/'contrast-bindings.protected.json', diagnostic_index['files']['contrast-bindings.protected.json'])
        diagnostic_targets = jpin(diagnostic_root/'primary-directional-targets.protected.json', diagnostic_index['files']['primary-directional-targets.protected.json'])
        diagnostic_documents = {}
        for row in diagnostic_rows:
            assert row['split'] == 'TRAIN' and row['parent_document_id'] in original['documents']
            document = CognitiveFrameDocument.from_mapping(row['document'])
            assert document.sha256 == diagnostic_index['document_sha256'][row['document_id']]
            parent = original['documents'][row['parent_document_id']]
            binding = diagnostic_bindings[row['document_id']]
            if row['comparison_kind'] == 'original':
                assert document.sha256 == parent.sha256 == binding['document_sha256'] == binding['parent_document_sha256']
                assert sha256(canonical({key: value for key, value in binding.items() if key != 'binding_sha256'})).hexdigest() == binding['binding_sha256']
            else:
                loaded['n0_semantic_contrasts.py'].verify_context_contrast(parent, document, binding, expected_binding_sha256=binding['binding_sha256'])
            target = diagnostic_targets[row['document_id']]
            assert target['document_sha256'] == document.sha256
            assert all(target[key] is False for key in ('training_eligible', 'evaluation_eligible', 'independent_qualification'))
            diagnostic_documents[row['document_id']] = document
        assert len(diagnostic_rows) == len(diagnostic_documents) == len(diagnostic_bindings) == len(diagnostic_targets) == 10
        diagnostic_output = namespace._bounded_path(str(ROOT/'rayan-personality/private-compile/rayan-n0-semantic-577240'), ROOT, file=False)
        diagnostic_session = sealed(diagnostic_output/'feature-session.protected.json', diagnostic_summary['new_closed_feature_session_sha256'])
        diagnostic_originals = lines(pin(diagnostic_output/'authentic-governed-contrasts.protected.jsonl', diagnostic_summary['protected_responses_sha256']))
        diagnostic_frames = {row['document_id']: row['feature_binding'] for row in diagnostic_originals}
        assert set(diagnostic_frames) == set(diagnostic_documents)
        diagnostic_store = FrozenFeatureStore.open(namespace._bounded_path(str(diagnostic_output/'feature-store'), ROOT, file=False), expected_manifest_sha256=diagnostic_session['feature_store']['manifest_sha256'])
        diagnostic_replay = FrozenFrameProducer.replay(diagnostic_store, config, diagnostic_session, expected_session_sha256=diagnostic_session['receipt_sha256'])

        def diagnostics(tag, reference=None, previous_facts=None):
            consumer = active.consumer()
            results_by_name = {}
            path = output/(tag+'-original-conditional-failures.protected.jsonl')
            compared = errors = 0
            errors_by_kind = Counter()
            by_fact = {}
            with path.open('xb') as stream:
                for row in diagnostic_rows:
                    name = row['document_id']
                    document = diagnostic_documents[name]
                    custody_guard()
                    produced = diagnostic_replay.produce(document)
                    assert produced.binding == diagnostic_frames[name]
                    response = successor_api.respond_with_governance(consumer, document, produced, diagnostic_session)
                    regions = diagnostic_targets[name]['review']['candidate_regions']
                    assert [value['candidate_id'] for value in regions] == [entry.candidate_id for entry in document.candidates]
                    targets = [{'field': field, 'facts': [{'pointers': [value['candidate_id']], 'available': True, 'value': int(value[key] == 'POSITIVE')} for value in regions]} for field, key in (('co_valid_probabilities', 'co_valid_region'), ('contraindications', 'contraindication_region'))]
                    fit = loaded['conditional_successor_report.py'].reviewed_region_fit(response['decision'], targets)
                    compared += sum(fit[field]['comparisons'] for field in ('co_valid_probabilities', 'contraindications'))
                    errors += sum(fit[field]['errors'] for field in ('co_valid_probabilities', 'contraindications'))
                    for target in targets:
                        field = target['field']
                        prediction = dict(zip(response['decision']['candidate_ids'][0], response['decision'][field][0]))
                        for fact in target['facts']:
                            pointer = fact['pointers'][0]
                            key = (row['comparison_kind'], field, name, pointer)
                            assert key not in by_fact
                            by_fact[key] = (prediction[pointer] >= .5) == bool(fact['value'])
                    errors_by_kind[row['comparison_kind']] += sum(fit[f]['errors'] for f in ('co_valid_probabilities', 'contraindications'))
                    record = {'document_id': name, 'comparison_kind': row['comparison_kind'], 'parent_document_id': row['parent_document_id'], 'document_sha256': document.sha256, 'response': response, 'original_region_fit': fit, 'independent_qualification': False}
                    stream.write(canonical(record)+b'\n')
                    results_by_name[name] = response
                    del produced, response
                    gc.collect()
            control_preference_changes = control_acceptable_changes = 0
            for row in diagnostic_rows:
                if row['comparison_kind'] in ('original', 'decisive_condition'): continue
                parent_name = next(parent['document_id'] for parent in diagnostic_rows if parent['comparison_kind'] == 'original' and parent['parent_document_id'] == row['parent_document_id'])
                first, second = results_by_name[parent_name], results_by_name[row['document_id']]
                control_preference_changes += first['preferred_candidate_ids'] != second['preferred_candidate_ids']
                control_acceptable_changes += first['acceptable_candidate_ids'] != second['acceptable_candidate_ids']
            assert compared == len(by_fact) == 60 and sum(by_fact.values()) == 60 - errors
            report = {'responses': 10, 'file_sha256': sha256(path.read_bytes()).hexdigest(),
                'binary_region_comparisons': compared, 'binary_region_errors': errors,
                'binary_errors_by_kind': dict(errors_by_kind),
                'irrelevant_control_preference_changes': control_preference_changes,
                'irrelevant_control_acceptable_set_changes': control_acceptable_changes,
                'independent_qualification': False}
            for label, prior in [('from_baseline', reference), ('from_previous_pass', previous_facts)]:
                if prior is not None:
                    report[label] = diagnostic_transitions(prior, by_fact)
            return report, by_fact

        def responses(tag):
            consumer = active.consumer()
            choices, broader = {}, {}
            response_path = output/(tag+'-governed-responses.protected.jsonl')
            loss_path = output/(tag+'-all-reviewed-objectives.protected.jsonl')
            rows = []
            count = 0
            with response_path.open('xb') as stream, loss_path.open('xb') as loss_stream:
                for packet_name, packet in packets.items():
                    for name, document in packet['documents'].items():
                        custody_guard()
                        produced = packet['replay'].produce(document)
                        assert produced.binding == packet['bindings'][name]
                        response = successor_api.respond_with_governance(consumer, document, produced, packet['session'])
                        assert not response['calibration_applicability']['applicable']
                        stream.write(canonical({'packet': packet_name, 'document_id': name,
                            'document_sha256': document.sha256, 'response': response}) + b'\n')
                        with torch.no_grad():
                            decision = active.model(produced.frame)
                            assert fingerprint(decision) == response['packet_sha256']
                            for case in packet['cases'].values():
                                key = (packet_name, case.case_id)
                                if case.document.sha256 != document.sha256 or key not in selected_cases:
                                    continue
                                batch = materialize_case(case, produced, packet['session'], config,
                                    expected_case_sha256=case.sha256, expected_artifact_sha256=packet['artifacts'],
                                    family_splits=packet['allocation']).batch
                                digest = batch.fingerprint()
                                assert digest == batch_by_case[key]
                                total, losses, coverage = objectives(decision, batch,
                                    loss_weights=phase_data[case.phase]['recipe'].loss_weights)
                                row = {'packet': packet_name, 'case_id': case.case_id, 'case_sha256': case.sha256,
                                    'phase': case.phase, 'batch_sha256': digest, 'total_loss': float(total),
                                    'field_loss': {field: float(value) for field, value in losses.items()},
                                    'available_counts': coverage,
                                    'descriptive_training_targets_not_independent_qualification': True}
                                rows.append(row)
                                loss_stream.write(canonical(row) + b'\n')
                                if case.phase == 'n2':
                                    choices[key] = decision_outcome(case, response)
                                    if packet_name == 'broader':
                                        broader[case.case_id] = response['decision']
                                del batch
                            del decision
                        count += 1
                        del produced, response
                        gc.collect()
                        if count % 20 == 0 or count == 236:
                            print(json.dumps({'stage': 'governed_response', 'state': tag, 'completed': count,
                                              'total': 236}), flush=True)
            assert count == 236 and len(rows) == 394 and len(choices) == 216 and len(broader) == 80
            response_bytes, loss_bytes = response_path.read_bytes(), loss_path.read_bytes()
            binding = loaded['cumulative_recovery.py'].recover_parent_measurements(
                response_bytes, loss_bytes,
                response_sha256=sha256(response_bytes).hexdigest(),
                objective_sha256=sha256(loss_bytes).hexdigest(),
                expected_documents=expected_documents, expected_batches=expected_batches,
                parent_model_sha256=model_fingerprint(active.model),
                parent_checkpoint_sha256=[p.manifest_sha256 for p in consumer.checkpoints])
            # These bytes were freshly produced and then verified by the same
            # readback routine used for the saved parent.
            binding['reused_completed_measurements'] = False
            return binding, rows, choices, broader

        def compare(base, now):
            before_rows, before_choices, before_broader = base
            rows, choices, broader = now
            outcomes = compare_choices(before_choices, choices, pair_keys)
            regions = comparison.paired_region_comparison(pairs, before_broader, broader)
            assert outcomes['both_contexts']['rank']['after_correct'] == regions['fields']['preferences']['after_both_contexts_correct']
            return {'choice_outcomes': outcomes, 'broader_pairs': regions,
                    'objectives': analyzer.compare_objectives(before_rows, rows)}

        for value in held:
            value.verify()
        custody_guard()
        model_bytes = sum(t.numel()*t.element_size() for t in active.model.state_dict().values())
        output_budget = 8*model_bytes + 4*(len(baseline_response_bytes) + len(baseline_objective_bytes)) + 2*1024**3
        disk = os.statvfs(output)
        assert disk.f_bavail*disk.f_frsize >= output_budget
        baseline = (baseline_objectives, baseline_choices, baseline_broader)
        previous = baseline
        baseline_diagnostics, baseline_facts = diagnostics('baseline')
        previous_facts = None
        assert baseline_diagnostics['binary_region_errors'] == 8
        print(json.dumps({'stage': 'baseline_reproduced', 'decisive_and_control_errors': 8,
                          'joint_preferences': 0, 'correct_top_sets': 25, 'valid_ancestry': 394,
                          'new_updates': 0}), flush=True)
        stages = []
        for number in (1, 2):
            custody_guard()
            tag = 'pass-'+str(number)
            directory = output/tag
            directory.mkdir(mode=0o700)
            initial_sha = model_fingerprint(active.model)
            assert initial_sha == (CURRENT_MODEL_SHA if number == 1 else stages[-1]['model_state_sha256'])
            code_hashes = current_code_hashes()
            artifacts = {role: ArtifactPin(source_artifacts[role]['path'], common[role]) for role in common}
            target = final_verified['manifests'][-1]['binding']['artifacts']['reviewed_targets']
            artifacts.update(reviewed_targets=ArtifactPin(target['path'], target['file_sha256']),
                             source_families=ArtifactPin(allocation_path, allocation_sha))
            auth = {'schema': AUTH_SCHEMA, 'authorization_id': NAME+':'+tag, 'phase': 'n2',
                'purpose': 'development_construction', 'source_class': 'governed_identity_targets',
                'private_gradient_authorized': True, 'mechanical_steps_authorized': False,
                'artifact_file_sha256': {k: v.sha256 for k, v in artifacts.items()},
                'model_config_sha256': sha256(canonical(asdict(config))).hexdigest(),
                'model_initial_state_sha256': initial_sha, 'recipe_sha256': recipe.fingerprint(),
                'code_sha256': code_hashes, 'owner_run_plan_sha256': OWNER_SHA,
                'case_selection_file_sha256': plan['selection_file_sha256'],
                'acceptance_authority': False, 'n0_approved': False, 'owner_fidelity_approved': False}
            auth_path = directory/'authorization.protected.json'
            artifacts['authorization'] = ArtifactPin(auth_path, write(auth_path, auth))
            pin(auth_path, artifacts['authorization'].sha256)
            admission = TeachingAdmission(artifacts, auth['model_config_sha256'], initial_sha,
                                          recipe.fingerprint(), code_hashes)
            loads = 0

            def loader(digest):
                nonlocal loads
                custody_guard()
                batch = materialize(*n2_lookup[digest])
                loads += 1
                if loads % 20 == 0:
                    print(json.dumps({'stage': 'native_batch_loaded', 'pass': number, 'load_count': loads,
                                      'optimizer_progress_not_inferred': True}), flush=True)
                return batch

            learned = advance_native_n2(active, recipe, admission, order=order, loader=loader,
                directory=directory, auxiliary=intermediate_verified['checkpoints'][-1], valid=final_verified['valid'])
            custody_guard()
            cp = learned['checkpoint']
            lineage = active.successors[-1]
            assert learned['lineage']['objective_final_state_sha256'] == fingerprint(auxiliary)
            assert cp['model_state_sha256'] != initial_sha
            print(json.dumps({'stage': 'native_checkpoint_saved', 'pass': number, 'steps': cp['step'],
                              'manifest_sha256': cp['manifest_sha256'], 'lineage_sha256': lineage.file_sha256,
                              'model_state_sha256': cp['model_state_sha256']}), flush=True)
            active = successor_api.CumulativeSuccessor.load(config, checkpoints,
                                                            successors=active.successors, device='cpu')
            assert model_fingerprint(active.model) == cp['model_state_sha256']
            assert active._verify()['valid'] == final_verified['valid']
            binding, rows, choices, broader = responses(tag)
            current = (rows, choices, broader)
            diagnostic, previous_facts = diagnostics(tag, baseline_facts, previous_facts)
            stage = {'pass': number, 'new_steps': cp['step'], 'initial_state_sha256': initial_sha,
                'model_state_sha256': cp['model_state_sha256'], 'manifest_sha256': cp['manifest_sha256'],
                'lineage_sha256': lineage.file_sha256, 'exact_native_reload': True, 'valid_ancestry': 394,
                'measurements': binding, 'baseline_comparison': compare(baseline, current),
                'diagnostics': diagnostic}
            if number == 2:
                stage['previous_pass_comparison'] = compare(previous, current)
            previous = current
            stages.append(stage)
            custody_guard()
            print(json.dumps({'stage': 'pass_assessed', 'pass': number, 'responses': 236, 'cases': 394,
                              'diagnostics': 10, 'assessment_sha256': sha256(canonical(stage)).hexdigest()}), flush=True)

        models['continued'] = active
        model_states['continued'] = stages[-1]['model_state_sha256']
        FrozenFeatureStore.open(diagnostic_store.path, expected_manifest_sha256=diagnostic_session['feature_store']['manifest_sha256'])
        closing = {}
        for tag, value in models.items():
            verified_now = value._verify(deep_custody=True)
            assert model_fingerprint(value.model) == model_states[tag]
            assert all(parameter.grad is None and not parameter.requires_grad for parameter in value.model.parameters())
            closing[tag] = {'model_state_sha256': model_states[tag],
                'checkpoint_manifest_sha256': [pin.manifest_sha256 for pin in verified_now['checkpoints']],
                'checkpoint_model_state_sha256': [m['model_state_sha256'] for m in verified_now['manifests']],
                'checkpoint_resume_sha256': [m['resume_sha256'] for m in verified_now['manifests']]}
        for value in held:
            value.verify()
        for packet in packets.values():
            FrozenFeatureStore.open(packet['store'].path, expected_manifest_sha256=packet['store'].manifest['manifest_sha256'])
        assert helper.inventory(overlay) == overlay_sha
        assert verify_prepared(source_artifacts['prepared_receipt']['path']) == preparation
        assert compiler.verify_compiled(compiled, expected_source_archive_sha256=common['source_package'],
                                       expected_receipt_sha256=helper.COMPILE_SEAL) == compiled_receipt
        for filename, path in public_paths.items():
            assert sha256(path.read_bytes()).hexdigest() == plan['helper_sha256'][filename]
        custody_guard()
        namespace._clean_code(code, REV)
        result = {'schema': 'alice-personality-native-curriculum-result-v1',
            'job_id': int(os.environ['SLURM_JOB_ID']), 'owner': 'mxrayan', 'isolation': isolation,
            'namespace_sha256': GUARD, 'worker_sha256': worker_sha, 'scientific_revision': REV,
            'owner_plan_sha256': OWNER_SHA, 'source_plan_sha256': PLAN_SHA, 'source_summary_sha256': SUMMARY_SHA,
            'parent_model_state_sha256': CURRENT_MODEL_SHA, 'live_custody_helper_sha256': LIVE_CUSTODY_SHA,
            'comparison_code_sha256': COMPARISON_SHA, 'source_and_final_states': closing,
            'complete_source_and_checkpoint_custody_verified': True, 'baseline_reuse_binding': baseline_recovery,
            'baseline_diagnostics': baseline_diagnostics, 'stages': stages, 'new_private_gradient_steps': 432,
            'updated_stages': ['n2'], 'calibration_applicable': False, 'new_targets_created': False,
            'experimental_weights_imported': False, 'natural_only': True, 'external_teacher': False,
            'estimated_live_memory_bytes': estimate, 'output_disk_budget_bytes': output_budget,
            'qualification': 'UNQUALIFIED', 'acceptance_authority': False, 'winner_selected': False,
            'n0_approved': False, 'personality_approved': False, 'generalization_test': False,
            'training_replay_retention_only': True, 'private_payload_exported': False}
    # Pinned files revalidate on stack exit. No success can precede that check.
    live_api.verify_active_namespace(namespace, isolation)
    result['receipt_sha256'] = sha256(canonical(result)).hexdigest()
    write(ROOT/'jobs'/(NAME+'.json'), result)
    print(json.dumps({'stage': 'native_curriculum_saved', 'receipt_sha256': result['receipt_sha256'],
                      'winner_selected': False}), flush=True)


if __name__ == '__main__':
    path = Path(os.environ['PERSONALITY_REPO_ROOT'])/'scripts/eipm/n1/enter_private_network_namespace.py'
    assert sha256(path.read_bytes()).hexdigest() == GUARD
    namespace = module('owner_native_curriculum_namespace', path)
    try:
        run(namespace)
    except BaseException as error:
        try:
            report_failure(error)
        finally:
            # Even unavailable stdout must not trigger a private traceback.
            raise SystemExit(2) from None
