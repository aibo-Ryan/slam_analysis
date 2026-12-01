"""Command line front end shared with the analysis GUI."""
import argparse
import json
import sys
from pathlib import Path

from .core import (new_project, load_project, import_calibration, register_data,
                   add_edge, read, write, audit, export_bundle, import_ring, import_intrinsics)


def main(argv=None):
    parser = argparse.ArgumentParser(description='多传感器项目：新机建档、外参链路审计、候选交付；不替代求解器')
    sub = parser.add_subparsers(dest='command', required=True)
    init = sub.add_parser('init'); init.add_argument('--directory', required=True); init.add_argument('--robot-id', required=True)
    imp = sub.add_parser('import-results'); imp.add_argument('--project', required=True); imp.add_argument('--source', required=True)
    imp.add_argument('--source-robot-id', required=True); imp.add_argument('--base-equivalent', action='store_true')
    ring = sub.add_parser('import-ring'); ring.add_argument('--project', required=True); ring.add_argument('--source', required=True)
    ring.add_argument('--source-robot-id', required=True)
    intr = sub.add_parser('import-intrinsics'); intr.add_argument('--project', required=True); intr.add_argument('--source', required=True)
    intr.add_argument('--sensor', required=True)
    edge = sub.add_parser('add-edge'); edge.add_argument('--project', required=True); edge.add_argument('--id', required=True)
    edge.add_argument('--target', required=True); edge.add_argument('--source', required=True)
    edge.add_argument('--matrix-file', required=True); edge.add_argument('--method', required=True)
    data = sub.add_parser('add-data'); data.add_argument('--project', required=True); data.add_argument('--file', required=True)
    data.add_argument('--role', required=True, choices=['calibration', 'validation', 'diagnostic'])
    check = sub.add_parser('audit'); check.add_argument('--project', required=True); check.add_argument('--verify-files', action='store_true')
    check.add_argument('--output')
    export = sub.add_parser('export'); export.add_argument('--project', required=True); export.add_argument('--output', required=True)
    export.add_argument('--cloud-mode', choices=['fused_base', 'front_lidar', 'rear_lidar'], default='fused_base')
    bag = sub.add_parser('audit-bag'); bag.add_argument('--project', required=True); bag.add_argument('--bag', required=True)
    bag.add_argument('--output', required=True); bag.add_argument('--samples', type=int, default=500)
    args = parser.parse_args(argv)
    try:
        if args.command == 'init':
            result = {'project': str(new_project(args.directory, args.robot_id))}
        elif args.command == 'import-results':
            import_calibration(args.project, args.source, args.source_robot_id, args.base_equivalent)
            result = {'project': args.project, 'status': 'imported; independent validation reset to pending'}
        elif args.command == 'import-ring':
            import_ring(args.project, args.source, args.source_robot_id)
            result = {'status': 'ring relative chain imported; base anchor still required'}
        elif args.command == 'import-intrinsics':
            import_intrinsics(args.project, args.source, args.sensor)
            result = {'status': 'camera intrinsics imported', 'sensor': args.sensor}
        elif args.command == 'add-edge':
            obj = read(args.matrix_file)
            add_edge(args.project, args.id, args.target, args.source, obj['T_target_source'], args.method, args.matrix_file)
            result = {'edge': args.id, 'direction': args.target+' <- '+args.source}
        elif args.command == 'add-data':
            register_data(args.project, args.file, args.role)
            result = {'registered': args.file, 'role': args.role}
        elif args.command == 'audit':
            result = audit(args.project, args.verify_files)
            if args.output:
                write(args.output, result)
        elif args.command == 'export':
            result = export_bundle(args.project, args.output, args.cloud_mode)
        else:
            if args.samples < 1 or args.samples > 10000:
                raise ValueError('每话题样本数应在1～10000之间')
            from .bag_audit import inspect_bag
            result = inspect_bag(args.project, args.bag, args.output, args.samples)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
        return 2 if args.command == 'audit' and result['errors'] else 0
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as ex:
        print('错误: '+str(ex), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
