import os


def is_file_processed(log_file, doc_id):
    if not os.path.exists(log_file):
        return False

    with open(log_file, 'r') as log_file:
        processed_ids_line = log_file.readline().strip()

    if processed_ids_line:
        processed_ids = set(processed_ids_line.split(','))
    else:
        processed_ids = set()

    return doc_id in processed_ids


def append_log(log_file, stuff):
    with open(log_file, 'a') as out:
        if os.path.getsize(log_file) > 0:
            out.write(f",{stuff}")
        else:
            out.write(stuff)


def file_exist(path):
    return os.path.exists(path)


def create_dir(path=None):
    if path and not file_exist(path):
        os.makedirs(path)
