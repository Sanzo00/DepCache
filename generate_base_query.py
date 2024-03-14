import logging
import sys
import os
import time
import json
import argparse
import numpy as np

from llama_index.core import (
    download_loader,
    load_index_from_storage,
    VectorStoreIndex,
    KnowledgeGraphIndex,
    StorageContext,
    ServiceContext,
    SimpleKeywordTableIndex,
)