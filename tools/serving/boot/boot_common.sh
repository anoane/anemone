# shellcheck shell=bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Sourced by the preset scripts beside it: preset_main PLACEMENT PRO FAST COMMAND. FAST is 0, 1 or, on the pipelines, long.
#   print    the command, nothing is started (the default)
#   serve    the server in the foreground
#   unit     the systemd unit, nothing is written
#   install  as root: the unit, enabled for every boot and started now. START=0 does not start it
#   remove   as root: stops the service and takes it out of the boot; keys and weights stay
set -euo pipefail
BOOT_FOLDER=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=boot.env
. "${BOOT_ENV:-$BOOT_FOLDER/boot.env}"

fail() { echo "$1" >&2; exit "${2:-2}"; }

helper_card() { # the RTX PRO 6000's number in PCI order
	[ -z "$HELPER_CARD" ] || { echo "$HELPER_CARD"; return; }
	local found
	found=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | sed -n 's/^\([0-9]*\), .*RTX PRO 6000.*/\1/p')
	[ "$(printf '%s' "$found" | grep -c .)" = 1 ] ||
		fail "no RTX PRO 6000 found, or more than one: set HELPER_CARD in boot.env"
	echo "$found"
}

long_layout() { # PLACEMENT: a prompt is read by the first 20 layers alone, so they lie on more cards, which read at once
	case $MAP_BITS,$1 in
	2.60,pp4_fitq2) echo "vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" ;;
	3.25,pp4_fitq2) echo "vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" ;;
	*) echo "vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" ;;
	esac
}

preset_words() { # PLACEMENT PRO FAST: fills the array words, everything behind the executable's name
	local placement=$1 pro=$2 fast=$3 card
	words=(serve "--placement=$placement")
	case $MAP_BITS,$placement in
	2.60,tp4_fitq2) [ "$fast" = 0 ] || words+=(--exactness=fast) ;;
	2.60,pp?_fitq2) ;;
	3.25,tp4_fitq2) # one session of 1M beside this map: room for chunks of 2,048 rows, and for these parts of fast
		words+=(--concurrency=multiple --wide_rows=2048)
		[ "$fast" = 0 ] || words+=(--exactness=fast)
		[ "$fast,$pro" != 1,0 ] || words+=(--prefill_join_tail=0 --prefill_fast_math=17)
		;;
	3.25,pp4_fitq2) words+=(--concurrency=single --wide_rows=2048) ;; # two sessions
	3.25,pp5_fitq2) ;;
	*) fail "boot.env: MAP_BITS=$MAP_BITS: 2.60 or 3.25" ;;
	esac
	# --exactness=fast sets nothing for prompts on the pipelines. Their fast is chunks of 2,048 rows and the faster arithmetic
	if [ "$fast" != 0 ] && [ "$placement" != tp4_fitq2 ]; then
		[[ " ${words[*]} " == *" --wide_rows=2048 "* ]] || words+=(--wide_rows=2048)
		words+=(--prefill_fast_math=1)
	fi
	if [ "$fast" = long ]; then
		words+=("--layout=$(long_layout "$placement")")
		# this cut leaves no room for the original weights of layers 32 to 39: the map has all layers
		[ "$MAP_BITS,$placement" != 2.60,pp5_fitq2 ] || words+=(--fitq2_original_from=40)
	fi
	if [ "$pro" = 1 ]; then
		card=$(helper_card)
		words+=("--tp_sum_card=$card")
	fi
	[ -z "$CARD_ORDER" ] || words+=("--card_order=$CARD_ORDER")
	words+=(--reasoning_effort=0 "--model_alias=$MODEL_ALIAS" "--bind_address=$BIND_ADDRESS" "--port=$PORT"
		--temperature=1 --top_p=1 --metrics=1 "--key_file=$KEY_FILE")
	# shellcheck disable=SC2206 # several options, no spaces inside one
	words+=($MORE_OPTIONS "--fitq2_dir=$FITQ2")
	[ -z "$OFFICIAL" ] || words+=("--safetensors_dir=$OFFICIAL")
	words+=("--model_dir=$DATA")
}

print_words() { # MARK INDENT: one word a line, in MARK where it has spaces
	local word
	for word in "${words[@]}"; do
		[[ $word != *" "* ]] || word=$1$word$1
		printf ' \\\n%s%s' "$2" "$word"
	done
}

print_command() {
	printf '%s' "CUDA_DEVICE_ORDER=PCI_BUS_ID $ANEMONE"
	print_words "'" "    "
	echo
}

print_unit() { # NAME
	cat << UNIT
# Written by tools/serving/boot/$1.sh of Anemone.
[Unit]
Description=Anemone $1, DeepSeek-V4.1-Flash-1214, FITQ 2.0 $MAP_BITS bpw
After=network-online.target
Wants=network-online.target
RequiresMountsFor=$ANEMONE $DATA $FITQ2${OFFICIAL:+ $OFFICIAL}
StartLimitIntervalSec=600
StartLimitBurst=3

[Service]
Type=simple
User=$SERVICE_USER
Group=$SERVICE_USER
WorkingDirectory=$DATA
Environment=CUDA_DEVICE_ORDER=PCI_BUS_ID
ExecStart=$ANEMONE$(print_words '"' $'\t')
KillMode=mixed
TimeoutStopSec=330
Restart=on-failure
RestartSec=30
UMask=0077
LimitCORE=0
LimitMEMLOCK=infinity
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
UNIT
}

install_unit() { # NAME
	local unit=/etc/systemd/system/$SERVICE_NAME.service home folder path group
	[ "$(id -u)" = 0 ] || fail "install needs root: sudo bash $0 install"
	[ -x "$ANEMONE" ] || fail "$ANEMONE is not there: build it and copy it there (BUILD.md)"
	id "$SERVICE_USER" > /dev/null 2>&1 ||
		useradd --system --home-dir "/var/lib/$SERVICE_USER" --create-home --shell /usr/sbin/nologin "$SERVICE_USER"
	for group in video render; do ! getent group $group > /dev/null || usermod -aG $group "$SERVICE_USER"; done
	# here the engine keeps which files of the map it has checked, so that it reads them for that only once
	home=$(getent passwd "$SERVICE_USER" | cut -d: -f6)
	for folder in .config .config/anemone; do
		install -d -m 0700 -o "$SERVICE_USER" -g "$SERVICE_USER" "$home/$folder"
	done
	for path in "$ANEMONE" "$DATA/tokenizer.bin" "$FITQ2/fitq_manifest.json" "${OFFICIAL:-$DATA/original.anemone}"; do
		runuser -u "$SERVICE_USER" -- test -r "$path" ||
			fail "the user $SERVICE_USER cannot read $path: chmod o+rX it and the folders above it" 1
	done
	install -d -m 0750 -o root -g "$SERVICE_USER" "$(dirname "$KEY_FILE")"
	if [ ! -e "$KEY_FILE" ]; then
		(umask 077 && "$ANEMONE" keygen --user=me > "$KEY_FILE")
		echo "$KEY_FILE: a new key for the user me (not shown); its whole line is the bearer key"
	fi
	chown "$SERVICE_USER:$SERVICE_USER" "$KEY_FILE"
	chmod 600 "$KEY_FILE"
	print_unit "$1" > "$unit"
	systemctl daemon-reload
	systemctl enable "$SERVICE_NAME.service"
	[ "${START:-1}" = 1 ] || { echo "$SERVICE_NAME: installed for the next boot, not started"; return; }
	systemctl restart "$SERVICE_NAME.service"
	echo "$SERVICE_NAME loads now: journalctl -fu $SERVICE_NAME, then curl http://$BIND_ADDRESS:$PORT/health"
}

preset_main() { # PLACEMENT PRO FAST COMMAND
	local name=$1
	[ "$2" = 0 ] || name+=_pro
	case $3 in 1) name+=_fast ;; long) name+=_long ;; esac
	case ${4:-print} in
	remove)
		[ "$(id -u)" = 0 ] || fail "remove needs root: sudo bash $0 remove"
		systemctl disable --now "$SERVICE_NAME.service"
		;;
	print | serve | unit | install)
		preset_words "$1" "$2" "$3"
		case ${4:-print} in
		print) print_command ;;
		unit) print_unit "$name" ;;
		install) install_unit "$name" ;;
		serve)
			ulimit -l unlimited 2> /dev/null || true # the loader's registered buffers
			CUDA_DEVICE_ORDER=PCI_BUS_ID exec "$ANEMONE" "${words[@]}"
			;;
		esac
		;;
	*) fail "$name.sh print | serve | unit | install | remove" ;;
	esac
}
