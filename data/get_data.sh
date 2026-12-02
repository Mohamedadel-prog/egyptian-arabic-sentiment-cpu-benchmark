#!/bin/bash
# Downloads the two public datasets used in the paper into this folder.
cd "$(dirname "$0")"
git clone --depth 1 https://github.com/mahmoudnabil/ASTD.git astd
git clone --depth 1 https://github.com/iabufarha/ArSarcasm-v2.git arsarcasm
