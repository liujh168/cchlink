#!/bin/bash
# Invoked inside a unique private staging directory on the blog server.
set -euo pipefail
host=cchlink.liujh168.com
site=/var/www/cchlink
conf=/etc/nginx/sites-available/cchlink-pwa
enabled=/etc/nginx/sites-enabled/cchlink-pwa
tls=/etc/letsencrypt/live/$host
tag=${PWD##*/}
[[ $EUID == 0 && $tag =~ ^v[0-9]{14}-[0-9a-f]{8}$ && $PWD == "$site/setup/$tag" ]]
exec 9>/run/cchlink-publish.lock
flock -n 9
release=$site/releases/$tag
switch() {
    ln -s "$1" "$site/.next-$tag"
    mv -Tf "$site/.next-$tag" "$site/current"
}
reload() {
    nginx -t && systemctl reload nginx
}
restore() {
    if [[ -s previous ]]; then
        switch "$(cat previous)"
        install -m644 nginx.before "$conf"
    else
        if [[ $(readlink "$enabled" || :) == "$conf" ]]; then unlink "$enabled"; fi
        if [[ $(readlink "$site/current" || :) == "$release" ]]; then unlink "$site/current"; fi
        if [[ -f "$conf" ]] && { cmp -s "$conf" nginx.conf || cmp -s "$conf" challenge.conf; }; then
            mv "$conf" nginx.inactive
        fi
    fi
    reload
}
if [[ ${1:-} == rollback ]]; then
    [[ -e live && $(readlink "$site/current") == "$release" ]]
    [[ $(readlink "$enabled") == "$conf" ]]
    cmp -s "$conf" nginx.conf
    restore
    mv live rolled-back
    echo "Rolled back $tag"
    exit
fi

[[ ! -e "$release" && ! -e previous && ! -e live ]]
[[ -d /var/www/certbot && -d /etc/nginx/sites-available && -d /etc/nginx/sites-enabled ]]
nginx -t
if [[ -L "$site/current" ]]; then
    old=$(readlink "$site/current")
    [[ $old =~ ^/var/www/cchlink/releases/v[0-9]{14}-[0-9a-f]{8}$ && -d $old ]]
    [[ $(readlink "$enabled") == "$conf" && ! -L "$conf" ]]
    cmp -s "$conf" "$site/setup/${old##*/}/nginx.conf"
    cp -p "$conf" nginx.before
    printf '%s\n' "$old" > previous
else
    [[ ! -e "$site/current" && ! -e "$conf" && ! -L "$conf" && ! -e "$enabled" && ! -L "$enabled" ]]
    : > previous
fi

(cd public && sha256sum -c --quiet ../SHA256SUMS)
install -d -m755 "$site/releases"
mv public "$release"
find "$release" -type d -exec chmod 755 {} +
find "$release" -type f -exec chmod 644 {} +
cat > challenge.conf <<'EOF'
server {
    listen 80;
    server_name cchlink.liujh168.com;
    location ^~ /.well-known/acme-challenge/ { root /var/www/certbot; }
    location / { return 404; }
}
EOF
trap 'rc=$?; trap - EXIT; if (( rc )); then echo "Restoring previous site" >&2; restore; fi; exit "$rc"' EXIT
if [[ ! -s previous ]]; then
    install -m644 challenge.conf "$conf"
    ln -s "$conf" "$enabled"
    reload
fi
if [[ ! -s "$tls/fullchain.pem" || ! -s "$tls/privkey.pem" ]]; then
    # Reuse the installed Certbot account. Do not register a new account or accept terms.
    certbot certonly -n --webroot -w /var/www/certbot -d "$host" --cert-name "$host" \
        --deploy-hook 'nginx -t && systemctl reload nginx'
fi
switch "$release"
install -m644 nginx.conf "$conf"
reload
verify() {
    local options=(--resolve "$host:443:127.0.0.1" --noproxy '*' --max-time 15 -fsS)
    curl "${options[@]}" "https://$host/" | cmp -s - "$release/index.html" &&
        curl "${options[@]}" "https://$host/sw.js" | cmp -s - "$release/sw.js"
}
for attempt in 1 2 3; do
    if verify; then
        touch live
        trap - EXIT
        echo "Verified $host $tag"
        exit 0
    fi
    sleep 1
done
exit 1
