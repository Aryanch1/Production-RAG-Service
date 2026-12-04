# Software Testing Fundamentals

The testing pyramid is a way of thinking about how many tests of each kind a project should have. The base of the pyramid is a large number of fast unit tests, the middle is a smaller number of integration tests, and the top is a very small number of slow end-to-end tests. The pyramid shape keeps the whole test suite fast and reliable.

A unit test checks one small piece of code, such as a single function, in isolation from the database and the network. Unit tests run in milliseconds, so developers run them on every change. An integration test checks that several pieces work together, for example that a service can save an order into a real database. An end-to-end test drives the whole application through the browser the way a user would.

Test driven development, or TDD, means writing the test before the code. The developer writes a failing test, writes just enough code to make the test pass, and then refactors the code while the tests keep it safe. TDD keeps design simple and gives the project a regression suite from day one.

Mocking replaces a real dependency with a fake one during a test. A mock database or a stub HTTP client lets a unit test run quickly and predictably, without waiting for external systems. Mocks should imitate the real dependency's behavior closely, or the tests will pass while the real system fails.

Continuous integration servers run the full test suite on every pull request. A failing build blocks the merge, so broken code rarely reaches the main branch.
