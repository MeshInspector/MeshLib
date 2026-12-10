#!/usr/bin/env bash
# Usage: sync_docker_image_tags.sh <linux|linux-vcpkg> <tag>
# Points <tag> of every family image at its source-checksum-* tag with
# `docker buildx imagetools create` (needs a prior docker login; run from
# the repository root). Exits 1 when some source-checksum-* tag is absent,
# i.e. the image must be built first; 0 when there is nothing to build;
# 2 when the registry does not answer, which says nothing about the images.
set -euo pipefail

family=$1
tag=$2

matrix_dir=.github/workflows/matrix

# "<image repository> <checksum-script distro>" lines
case "${family}" in
  linux)
    pairs=$(
      jq -r '.[] | "ghcr.io/meshinspector/meshlib-\(.distro)\(if .arch == "arm64" then "-arm64" else "" end) \(.distro)"' "${matrix_dir}/docker-images-linux.json"
      jq -r '.[] | "ghcr.io/meshinspector/meshlib-emscripten-build-c-bindings-\(.emsdk_image) emscripten-build-c-bindings"' "${matrix_dir}/docker-images-emscripten-c-bindings.json"
    ) ;;
  linux-vcpkg)
    pairs=$(jq -r '.[] | "ghcr.io/meshinspector/meshlib-\(.os)-vcpkg-\(.arch) \(.os)-vcpkg"' "${matrix_dir}/docker-images-linux-vcpkg.json") ;;
  *)
    echo "unknown image family ${family}: nothing to sync" >&2
    exit 0 ;;
esac

# transient failures (timeouts, 408, 429, 5xx) are retried
curl_retry=(curl -sS --retry 5 --retry-delay 5 --connect-timeout 20)

registry_error() {
  echo "::error::sync_docker_image_tags.sh: $1; the registry does not answer, so nothing is known about the images" >&2
  exit 2
}

# the result of the last http_get: the status code, and the headers and the body
http_code=
http_out=
http_get() {
  http_out=$("${curl_retry[@]}" -w '\nhttp_code: %{http_code}\n' "$@" | tr -d '\r') || registry_error "no answer from ${!#}"
  http_code=$(awk '$1 == "http_code:" { code = $2 } END { print code }' <<< "${http_out}")
}

# sets `digest` to the manifest digest of <repo>:<tag> (public ghcr.io images, anonymous token),
# or to nothing if the tag or the whole image is absent
digest=
get_digest() {
  local path=${1#ghcr.io/} token
  digest=
  http_get "https://ghcr.io/token?scope=repository:${path}:pull"
  case "${http_code}" in
    200) ;;
    # an image that was never pushed
    401|403|404) return 0 ;;
    *) registry_error "HTTP ${http_code} from the token service for ${path}" ;;
  esac
  token=$(sed '$d' <<< "${http_out}" | jq -r .token)
  http_get -I -H "Authorization: Bearer ${token}" \
    -H "Accept: application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json,application/vnd.docker.distribution.manifest.v2+json,application/vnd.oci.image.manifest.v1+json" \
    "https://ghcr.io/v2/${path}/manifests/$2"
  case "${http_code}" in
    200) digest=$(awk 'tolower($1) == "docker-content-digest:" { d = $2 } END { print d }' <<< "${http_out}") ;;
    404) ;;
    *) registry_error "HTTP ${http_code} for the manifest of $1:$2" ;;
  esac
}

# `docker buildx imagetools create` with retries
retag() {
  local i
  for i in 1 2 3; do
    if docker buildx imagetools create -t "$1" "$2" >&2; then return 0; fi
    sleep 10
  done
  return 1
}

while read -r repo distro; do
  hash_tag=$("$(dirname "$0")"/docker_image_source_checksum.sh "${distro}")
  get_digest "${repo}" "${hash_tag}"
  hash_digest=${digest}
  if [ -z "${hash_digest}" ]; then
    # one-time migration: copy an image built before the move from Docker Hub
    if ! docker buildx imagetools create -t "${repo}:${hash_tag}" "docker.io/meshlib/${repo##*/}:${hash_tag}" >&2; then
      echo "${repo}:${hash_tag} absent, needs building" >&2
      exit 1
    fi
  else
    get_digest "${repo}" "${tag}"
    if [ "${digest}" = "${hash_digest}" ]; then
      echo "${repo}:${tag} -> ${hash_tag} (already)" >&2
      continue
    fi
  fi
  # the image exists, so a failure here is not a reason to build it
  retag "${repo}:${tag}" "${repo}:${hash_tag}" || registry_error "cannot point ${repo}:${tag} at ${hash_tag}"
  echo "${repo}:${tag} -> ${hash_tag}" >&2
done <<< "${pairs}"
