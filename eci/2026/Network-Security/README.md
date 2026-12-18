![alt text](image.png)

• The four elements of securing communications are:
1) Data Integrity - Guarantees that the message was not 
altered. 
2) Origin Authenticity - Guarantees that the message is 
not a forgery and it actually comes from whom it states. 
3) Data Confidentiality - Guarantees that only authorized 
users can read the message. 
4) Data Non-Repudiation - Guarantees that the sender 
cannot repudiate, or refute, the validity of a message 
sent


DH is key exchange protocol
• Diffie-Hellman allows two parties to 
establish a shared secret key without 
directly exchanging the key itself


TCP slower, reliable
UDP faster, unreliable

The Public Key Infrastructure 
(PKI) consists of specifications, 
systems, and tools that are used 
to create, manage, distribute, use, 
store, and revoke digital 
certificates


Phase 1: TLS Handshake
(Asymmetric Encryption)
• Establishes a secure session 
and verifies identities via 
certificates
• Negotiates encryption
algorithms and keys
• Phase 2: Data 
Transmission (Symmetric
Encryption)
• Encrypts all data using a 
shared session key.


ype of servers:
• Primary (master, primary name servers)
• Contains full authoritative records about managed domains
• Each domain only one primary server
• Secondary (slave, secondary name servers)
• Stores authoritative copies from primary servers
• Backup (caching-only name servers)
• Accept requests and forward to other servers
• Cache responses
• Offers non-authoritative responses (can be not actual)


Gateway
• Server or system that serves as an 
entry or exit point for email traffic,

Relays
• Mail server that passes email 
messages from one server to 
another.

MIME is a standard 
that extends the format 
of email to support text 
in character sets 
beyond ASCII, as well 
as attachments of 
multimedia content like 
images, audio, video, 
and application files.

SMTP runs over TCP

SPF is an email authentication protocol designed to detect 
and prevent sender address forgery defined in RFC 7208


DKIM (standardized in RFC 6376) is an email authentication method 
that uses cryptographic techniques to verify that a message was indeed 
sent by the proper domain and that its contents have not been altered 
during transit.





