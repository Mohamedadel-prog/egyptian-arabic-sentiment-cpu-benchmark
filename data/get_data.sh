#!/bin/bash
# Downloads the two public datasets at the exact commits used in the paper.
set -e
cd "$(dirname "$0")"
git clone https://github.com/mahmoudnabil/ASTD.git astd && git -C astd checkout 0eac69a559bbc38a2cf06266411fa8bf47eed042
git clone https://github.com/iabufarha/ArSarcasm-v2.git arsarcasm && git -C arsarcasm checkout eb85513e133cfc67e30aca4968fadbe2594fcb42
