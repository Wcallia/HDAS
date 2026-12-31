"""Call the frozen worker with recovery evidence and B1 restart path only."""
import sys
import settings
settings.configure()

# Import by explicit path because this wrapper is also named worker.py.
import importlib.util
spec = importlib.util.spec_from_file_location('p16_frozen_worker', settings.DOC / 'worker.py')
frozen_worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen_worker)

if __name__ == '__main__':
    if sys.argv[1] == 'preflight':
        from verify import preflight
        preflight()
    elif sys.argv[1] == 'verify_training':
        from verify import verify_training
        verify_training()
    elif sys.argv[1] == 'aggregate':
        from independent import main
        main()
        frozen_worker.main()
        from independent import verify_gates
        verify_gates()
    else:
        frozen_worker.main()
