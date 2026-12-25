#!/usr/bin/env python3
"""Enroll the suspect identity from a folder of photos.

Usage:
    python enroll_suspect.py [photo_folder] [threshold]

Default photo_folder is suspect/photos (converted JPEGs). HEIC is supported
when ffmpeg is available.
"""

import sys

import suspect_face


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else suspect_face.PHOTO_DIR
    threshold = float(sys.argv[2]) if len(sys.argv) > 2 else None
    print("Enrolling from:", folder)
    if threshold is not None:
        print("Threshold:", threshold)
    result = suspect_face.enroll_from_folder(folder, threshold=threshold)
    print("DONE:", result)


if __name__ == "__main__":
    main()
