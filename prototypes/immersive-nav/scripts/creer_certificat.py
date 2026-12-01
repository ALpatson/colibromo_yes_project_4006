"""
Crée un certificat HTTPS auto-signé pour tester sur le réseau local.
Safari (iPhone) exige le https pour le gyroscope et la caméra.
Relancer ce script si l'adresse IP du PC change (autre réseau).
"""

import datetime
import ipaddress
import os
import socket

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

DOSSIER = r"data\work\certificat"
os.makedirs(DOSSIER, exist_ok=True)

# Adresses du PC : le certificat les mentionne (localhost + adresses du réseau)
adresses = {"127.0.0.1"}
try:
    adresses.update(socket.gethostbyname_ex(socket.gethostname())[2])
except OSError:
    pass

# 1. Clé secrète
cle = rsa.generate_private_key(public_exponent=65537, key_size=2048)

# 2. Certificat signé par cette même clé ("auto-signé"), valable 1 an
nom = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "colibrimo-local")])
noms_valides = x509.SubjectAlternativeName(
    [x509.DNSName("localhost")]
    + [x509.IPAddress(ipaddress.ip_address(a)) for a in sorted(adresses)]
)
maintenant = datetime.datetime.now(datetime.UTC)
certificat = (
    x509.CertificateBuilder()
    .subject_name(nom)
    .issuer_name(nom)
    .public_key(cle.public_key())
    .serial_number(x509.random_serial_number())
    .not_valid_before(maintenant - datetime.timedelta(days=1))
    .not_valid_after(maintenant + datetime.timedelta(days=365))
    .add_extension(noms_valides, critical=False)
    .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
    .sign(cle, hashes.SHA256())
)

# 3. Écriture des deux fichiers
with open(os.path.join(DOSSIER, "cle.pem"), "wb") as f:
    f.write(
        cle.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
with open(os.path.join(DOSSIER, "cert.pem"), "wb") as f:
    f.write(certificat.public_bytes(serialization.Encoding.PEM))

print("Certificat créé dans", DOSSIER)
print("Adresses couvertes :", ", ".join(sorted(adresses)))
