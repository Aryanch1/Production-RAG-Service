# REST API Design Principles

A REST API treats everything as a resource. A resource is any piece of information the API exposes, such as a user, an order, or a product, and each resource is identified by a unique URL like /users/42. Clients interact with resources using the standard HTTP methods: GET reads a resource, POST creates a resource, PUT replaces a resource, PATCH updates part of a resource, and DELETE removes a resource.

HTTP status codes tell the client what happened. A 200 status code means the request succeeded. A 201 status code means a new resource was created. A 400 status code means the client sent a bad request, a 404 status code means the resource was not found, and a 500 status code means the server failed.

Idempotency means making the same request many times has the same effect as making it once. GET, PUT, and DELETE are idempotent methods, so a client can safely retry them after a network failure. POST is not idempotent, because retrying a POST can create duplicate resources.

Good REST APIs are stateless: the server does not remember the client between requests, and every request carries all the information the server needs, usually an authentication token in the Authorization header. Stateless design makes the API easy to scale horizontally behind a load balancer.

Versioning protects existing clients when the API changes. Most teams put the version in the URL, such as /v1/users and /v2/users, and keep the old version running until clients migrate.
