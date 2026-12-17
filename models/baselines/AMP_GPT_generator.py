"""Entry point for the documented AMP-Designer ACP adaptation."""
import sys
from run_AMP_Designer import main
if __name__ == "__main__":
    sys.argv[1:1] = ["--stage", 'generate-gpt']
    main()
