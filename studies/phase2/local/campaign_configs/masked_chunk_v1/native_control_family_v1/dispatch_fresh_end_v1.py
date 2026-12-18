"""Exact predeclared fresh-END retrieval control; no predictive initialization."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import masked_chunk_pretrain as producer
import masked_retrieval_transfer as transfer


def projection(config):
    value = copy.deepcopy(transfer.joint.native_train.DEFAULTS | config)
    for key in ('resource_decision', 'pins', 'backend'):
        value['joint'].pop(key, None)
    for key in ('pins', 'backend'):
        value[transfer.KEY].pop(key, None)
    return hashlib.sha256(producer.canonical(value)).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('seal', 'train'))
    parser.add_argument('--config-pin', required=True)
    parser.add_argument('--output')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(producer.read_pin(json.loads(args.config_pin)))
    decision = transfer.guarded_json(cfg['joint']['resource_decision'])
    producer.require(decision['dispatch_source'] == producer.file_pin(__file__)
                     and decision['consumer_source'] == producer.file_pin(transfer.__file__)
                     and decision['producer_sources'] == producer.implementations(), 'Scientific source changed')
    producer.require(decision['configuration_without_authority_sha256'] == projection(cfg)
                     and decision['authorized_run_ids'] == [cfg['run_id']]
                     and decision['authorized_operation'] == 'serial_scientific_native_masked_fresh_end_fixed10000',
                     'Exact fresh-END declaration not authorized')
    plan = json.loads(producer.read_pin(decision['predeclared_control_family']))
    arm = plan['planned_fresh_retrieval_arms'][0]
    producer.require(arm['run_id'] == cfg['run_id'] and arm['readout'] == 'end'
                     and arm['pretrained_selection'] is None
                     and cfg[transfer.KEY]['selection'] is None and cfg[transfer.KEY]['readout'] == 'end',
                     'Predeclared independent fresh-END control changed')
    completed = json.loads(producer.read_pin(decision['latest_gpu_whole_completion']))
    producer.require(completed['observed_status'] == 'actual_whole_background_tool_completion_delivered'
                     and completed['actual_cli_exit_code'] == 0
                     and completed['scientific_result']['status'] == 'completed'
                     and completed['scientific_result']['step'] == 10000
                     and completed['scientific_result']['run_id'] == plan['current_transfer_run_id'],
                     'Actual previous masked-transfer GPU completion required')
    producer.require(cfg['steps'] == 10000 and cfg['joint']['role'] == 'scientific'
                     and cfg['joint']['precision'] == 'bf16' and cfg['device'] == 'cuda'
                     and cfg['document_microbatch'] == cfg['eval_microbatch'] == 32,
                     'Measured scientific execution shape changed')
    output = transfer.joint.BASE / 'local/runs' / cfg['run_id']
    producer.resource_guard(output, {'max_output_bytes': decision['maximum_planned_run_bytes'],
                                    'other_committed_bytes': decision['other_outstanding_commitments_bytes']},
                            decision['maximum_planned_run_bytes'] if not output.exists() else 0)
    if args.operation == 'seal':
        producer.require(args.output is not None and not args.resume, 'Seal invocation differs')
        result = transfer.seal(cfg, args.output)
    else:
        producer.require(args.output is None, 'Train cannot redirect outputs')
        result = transfer.run(cfg, args.resume)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
