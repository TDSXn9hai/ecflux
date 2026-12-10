"""Teacher experiment entrypoint with distributed cleanup on exceptional exit."""
import torch
from distill import main

if __name__ == "__main__":
    try:
        main()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
